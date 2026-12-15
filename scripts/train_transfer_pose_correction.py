"""Fit bounded placement corrections on transferred and jittered donor poses."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

import numpy as np

from equipment_fitter.data import rgba, save_json
from equipment_fitter.rigid_motion import visible_pixels
from measure_lpc_tool_swing import fit_silhouette, tile
from measure_mana_world_chop_transfer import animation, load_sources, load_sprite
from train_action_held_out_ranker import SEEDS, VALIDATION_ACTIONS, load_frames
from train_authored_pose_ranker import (
    CONFIG, DATASET, HOLDOUT, candidate_grid, evaluate_placements, placed_candidates, target_ious,
)


OUTPUT = Path("runs/mana-world-transfer-correction")
CONDITIONS = ("jitter", "transfer")
PENALTIES = (10.0, 1.0, 0.1, 0.01)
FRACTIONS = (0.0, 0.25, 0.5, 1.0)
CORRECTION_UNITS = np.array([8.0, 8.0, 60.0])


@dataclass(frozen=True)
class Example:
    action: str
    inputs: np.ndarray
    iou: np.ndarray


def reference_geometry(reference, grip):
    y, x = np.nonzero(visible_pixels(reference))
    offsets = np.column_stack((x, y)) - grip
    return np.r_[offsets.mean(axis=0) / 32.0, offsets.std(axis=0) / 16.0,
                 np.quantile(np.linalg.norm(offsets, axis=1), 0.9) / 48.0, len(x) / 512.0]


def pose_features(clean, target_shape, donor_shape, grip, prior):
    x, y = np.rint(np.asarray(grip) + prior[:2]).astype(int)
    body = visible_pixels(clean)
    body_y, body_x = np.nonzero(body)
    padded = np.pad(body, 13)
    # Sample where the transferred grip lies relative to the body contour.
    # A patch can be transparent when the donor places the grip off the body.
    coverage = np.zeros((3, 3))
    if -3 <= x < body.shape[1] + 3 and -3 <= y < body.shape[0] + 3:
        for row, dy in enumerate((-8, 0, 8)):
            for col, dx in enumerate((-8, 0, 8)):
                coverage[row, col] = padded[y + dy + 11:y + dy + 16, x + dx + 11:x + dx + 16].mean()
    angle = np.deg2rad(prior[2])
    return np.r_[target_shape, donor_shape, prior[:2] / 24.0, np.cos(angle), np.sin(angle),
                 (np.array([x, y]) - [body_x.mean(), body_y.mean()]) / 32.0, coverage.ravel()]


def scored_example(frame, donor_shape, grip, prior, manifest):
    grid = candidate_grid(manifest, prior)
    features = pose_features(frame.clean, reference_geometry(frame.reference, grip), donor_shape, grip, grid[0])
    overlaps = target_ious(placed_candidates(frame.reference, grip, grid), frame.target)
    return Example(frame.action, features, np.asarray(overlaps))


def describe_grid(overlaps, corrections):
    translation = corrections[:, 2] == 0
    rotation = (corrections[:, :2] == 0).all(axis=1)
    return {"baseline_iou": overlaps[0], "translation_only_iou": overlaps[translation].max(),
            "rotation_only_iou": overlaps[rotation].max(), "joint_grid_iou": overlaps.max()}


def prepare(frames, manifest, corrections):
    training = [frame for frame in frames if frame.split == "train"]
    validation = [frame for frame in frames if frame.split == "validation"]
    if {frame.item for frame in training} & {frame.item for frame in validation}:
        raise ValueError("Validation designs overlap with the training designs")
    grip = tuple(manifest["training_reference_grip_px"])
    tracks = defaultdict(dict)
    for frame in training:
        valid = np.ones(frame.target.size[::-1], dtype=bool)
        fit = fit_silhouette([("stand", frame.reference)], frame.target, valid, grip)
        tracks[frame.track_key][frame.item] = (np.asarray(fit["pose"]), reference_geometry(frame.reference, grip))

    transfer, jitter, donors = [], {seed: [] for seed in SEEDS}, defaultdict(set)
    rngs = {seed: np.random.default_rng(seed) for seed in SEEDS}
    for frame in training:
        track = tracks[frame.track_key]
        donor = min((item for item in track if item != frame.item), default=None)
        if donor is None:
            continue
        prior, shape = track[donor]
        transfer.append(scored_example(frame, shape, grip, prior, manifest))
        donors[frame.action].add(donor)
        for seed, rng in rngs.items():
            own_pose = track[frame.item][0]
            perturbation = corrections[rng.integers(len(corrections))] * CORRECTION_UNITS
            jitter[seed].append(scored_example(frame, shape, grip, own_pose + perturbation, manifest))

    folds = {}
    for action in VALIDATION_ACTIONS:
        action_hashes = {frame.body_hash for frame in frames if frame.action == action}
        excluded = {frame.action for frame in frames if frame.body_hash in action_hashes} | {action}
        indices = [index for index, example in enumerate(transfer) if example.action not in excluded]
        scored, used_donors = [], set()
        for frame in validation:
            if frame.action != action:
                continue
            track = tracks[frame.track_key]
            donor = min(track)
            used_donors.add(donor)
            prior, shape = track[donor]
            scored.append(scored_example(frame, shape, grip, prior, manifest))
        if not indices or not scored:
            raise ValueError(f"{action} must have disjoint training and validation examples")
        grids = [describe_grid(example.iou, corrections) for example in scored]
        folds[action] = (indices, scored, {
            "excluded_training_actions": sorted(excluded),
            "training_frames": len(indices),
            "validation_frames": len(scored),
            "donor_items": sorted(used_donors),
            **{metric: mean(grid[metric] for grid in grids) for metric in grids[0]},
        })
    return {"transfer": {seed: transfer for seed in SEEDS}, "jitter": jitter}, folds, donors


def fit(examples, corrections, penalty):
    features = np.stack([example.inputs for example in examples])
    labels = corrections[[example.iou.argmax() for example in examples]]
    center = features.mean(axis=0)
    intercept = labels.mean(axis=0)
    centered = features - center
    matrix = centered.T @ centered + penalty * np.eye(centered.shape[1])
    coefficients = np.linalg.solve(matrix, centered.T @ (labels - intercept))
    return center, intercept, coefficients


def nearest_correction(model, features, corrections, fraction):
    center, intercept, coefficients = model
    prediction = ((features - center) @ coefficients + intercept) * fraction
    return int(np.argmin(np.sum((corrections - prediction) ** 2, axis=1)))


def validate(training, folds, corrections):
    outcomes = {}
    for condition, seeds in training.items():
        trials = []
        for penalty in PENALTIES:
            models = {
                action: {seed: fit([examples[index] for index in indices], corrections, penalty)
                         for seed, examples in seeds.items()}
                for action, (indices, _, _) in folds.items()
            }
            for fraction in FRACTIONS:
                details = {
                    action: {str(seed): mean(row.iou[nearest_correction(model, row.inputs, corrections, fraction)]
                                             for row in scored)
                             for seed, model in models[action].items()}
                    for action, (_, scored, _) in folds.items()
                }
                means = {action: mean(scores.values()) for action, scores in details.items()}
                trials.append({"penalty": penalty, "fraction": fraction, "validation_iou": details,
                               "action_mean_iou": mean(means.values()),
                               "all_actions_at_least_baseline": all(
                                   score >= folds[action][2]["baseline_iou"] - 1e-8 for action, score in means.items())})
        outcomes[condition] = {"trials": trials, "selected": {
            "pooled": max(trials, key=lambda row: row["action_mean_iou"]),
            "guarded": max((row for row in trials if row["all_actions_at_least_baseline"]),
                           key=lambda row: row["action_mean_iou"]),
        }}
    return outcomes


def chop_donor_features(config_path, cache):
    config = json.loads(config_path.read_text())
    prefix = f'{config["weapon_folder"]}/{config["donor"]}'
    files = {f"{prefix}{ext}": config["sha256"][f"{prefix}{ext}"] for ext in (".xml", ".png")}
    assets = load_sources({**config, "sha256": files}, cache, False)
    sprite = load_sprite(assets, f"{prefix}.xml")
    return {
        view: reference_geometry(animation(sprite, config["reference_action"], view, config)[0][2],
                                 config["reference_grip_px"][config["donor"]][view])
        for view in config["views"]
    }


def score_test(model, fraction, corrections, donor, manifest, holdout, output):
    def choose(case, clean, reference, grip, poses):
        view = case.rsplit("-", 1)[-1]
        features = pose_features(clean, reference_geometry(reference, grip), donor[view], grip, poses[0])
        return nearest_correction(model, features, corrections, fraction)

    cases = evaluate_placements(choose, manifest, holdout, output)
    frames = [row for rows in cases.values() for row in rows]
    return {"mean_iou": {key: mean(row[key] for row in frames)
                         for key in ("baseline_iou", "ranked_iou", "candidate_search_iou")},
            "changed": sum(row["candidate_changed"] for row in frames),
            "improved": sum(row["ranked_iou"] > row["baseline_iou"] + 1e-8 for row in frames),
            "worsened": sum(row["ranked_iou"] < row["baseline_iou"] - 1e-8 for row in frames),
            "frames": cases}


def chop_grid_diagnostic(manifest, corrections, holdout):
    previous = json.loads((holdout / "summary.json").read_text())
    cases = {}
    for case, record in previous["results"].items():
        folder = holdout / case
        reference, target = [rgba(folder / f"{name}.png") for name in ("reference", "target")]
        motion = json.loads((folder / "same_action-motion.json").read_text())
        grip = tuple(motion["source_grip_px"])
        cases[case] = []
        for index, frame in enumerate(motion["frames"]):
            poses = candidate_grid(manifest, (*frame["offset_px"], frame["angle_degrees"]))
            truth = tile(target, index, 0, motion["frame_size"][0])
            overlaps = np.asarray(target_ious(placed_candidates(reference, grip, poses), truth))
            scores = describe_grid(overlaps, corrections)
            wide_search = record["visible_iou"]["target_search"][str(index)]
            cases[case].append({"source_cel": record["target_cels"][index], **scores,
                                "wide_target_search_iou": wide_search})
    rows = [row for frames in cases.values() for row in frames]
    return {"means": {key: mean(row[key] for row in rows) for key in rows[0] if key.endswith("_iou")},
            "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/mana-world"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest = json.loads(args.config.read_text())
    corrections = candidate_grid(manifest, (0, 0, 0)) / CORRECTION_UNITS
    training, folds, donors = prepare(load_frames(args.dataset), manifest, corrections)
    validation = validate(training, folds, corrections)
    transfer = training["transfer"][SEEDS[0]]
    report = {"training_frames_by_action": dict(Counter(row.action for row in transfer)),
              "training_donors_by_action": {action: sorted(items) for action, items in donors.items()},
              "seeds": SEEDS, "folds": {action: fold[2] for action, fold in folds.items()},
              "validation": validation}
    save_json(args.output / "calibration.json", report)
    donor = chop_donor_features(Path(manifest["parent_protocol"]), args.cache)
    report["reserved_chop"] = {}
    for condition, settings in validation.items():
        evaluated = report["reserved_chop"][condition] = {}
        for policy, setting in settings["selected"].items():
            evaluated[policy] = {}
            for seed, examples in training[condition].items():
                folder = args.output / condition / policy / str(seed)
                model = fit(examples, corrections, setting["penalty"])
                save_json(folder / "model.json", {"center": model[0].tolist(), "intercept": model[1].tolist(),
                                                  "coefficients": model[2].tolist(), "fraction": setting["fraction"]})
                evaluated[policy][str(seed)] = score_test(model, setting["fraction"], corrections, donor, manifest,
                                                         args.holdout, folder)
            score = mean(row["mean_iou"]["ranked_iou"] for row in evaluated[policy].values())
            print(f"{condition}, {policy} policy: reserved chop IoU {score:.4f}", flush=True)
    report["chop_target_guided_diagnostic"] = chop_grid_diagnostic(manifest, corrections, args.holdout)
    save_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
