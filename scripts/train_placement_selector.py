"""Compare geometry and learned pairwise selection on one frozen proposal bank."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from equipment_fitter.data import rgba, save_json
from equipment_fitter.rigid_motion import render_equipment_atlas, visible_pixels
from measure_lpc_tool_swing import tile
from measure_mpfb_equipment_variations import silhouette_iou
from measure_placement_proposals import OUTPUT, attachment_points, frame_image, image
from train_action_held_out_ranker import VALIDATION_ACTIONS
from train_authored_pose_ranker import DATASET, HOLDOUT, placed_candidates, target_ious


PENALTIES = (0.1, 0.01, 0.001)
MARGINS = (None, 0.30, 0.15, 0.05, 0.0)
FEATURES = ("attachment_distance", "translation", "rotation", "grip_body_support",
            "body_overlap", "retained_area", "x_shift", "y_shift", "facing_cosine",
            "facing_sine", "grip_height")


def describe(root, row, family, with_target=False):
    clean = frame_image(root, row, "base")
    reference = image(root, row["folder"], "reference")
    grip = tuple(row["grip"])
    poses = np.asarray(row["candidates"][family])
    candidates = list(placed_candidates(reference, grip, poses))
    body = visible_pixels(clean)
    pivot = poses[:, :2] + grip
    centers = attachment_points(clean, pivot[0])
    if not len(centers):
        centers = pivot[:1]
    distance = np.linalg.norm(pivot[:, None, :] - centers[None, :, :], axis=2).min(axis=1)
    motion = poses - poses[0]
    angles = np.radians(poses[:, 2])
    padded = np.pad(body, 3)
    support, overlap, retained = [], [], []
    ref_area = np.count_nonzero(visible_pixels(reference))
    for (x, y), candidate in zip(np.rint(pivot).astype(int), candidates, strict=True):
        patch = padded[y:y+7, x:x+7] if 0 <= x < body.shape[1] and 0 <= y < body.shape[0] else None
        support.append(float(patch.mean()) if patch is not None else 0.0)
        mask = visible_pixels(candidate)
        area = np.count_nonzero(mask)
        overlap.append(np.count_nonzero(mask & body) / max(area, 1))
        retained.append(area / max(ref_area, 1))
    height = pivot[:, 1] / clean.height
    features = np.column_stack((distance / 24, np.linalg.norm(motion[:, :2], axis=1) / 32,
                                np.abs(motion[:, 2]) / 120, support, overlap, retained,
                                motion[:, :2] / 24, np.cos(angles), np.sin(angles), height))
    if not with_target:
        return features
    labels = target_ious(candidates, frame_image(root, row, "target"))
    return features, np.asarray(labels)


def geometry_score(features):
    return -features[:, 0] - 0.35 * features[:, 1] - 0.25 * features[:, 2] + 0.3 * features[:, 3]


def pair_differences(features, iou):
    differences = []
    for better in np.argsort(-iou, kind="stable")[:5]:
        gap = iou[better] - iou
        worse = np.flatnonzero(gap >= 0.05)
        if not len(worse):
            continue
        # Near misses give the ranker examples where several placements
        # look plausible. The starting fit is another useful comparison.
        close = worse[np.argsort(gap[worse], kind="stable")[:3]]
        negatives = dict.fromkeys([*close, worse[np.argmax(gap[worse])], *(worse[worse == 0])])
        differences.extend(features[better] - features[index] for index in negatives)
    return differences


def fit_ranker(differences, penalty):
    matrix = np.asarray(differences)
    if matrix.ndim != 2 or not len(matrix):
        raise ValueError("The training split has no candidate pairs with different target IoU")
    scale = np.maximum(np.sqrt((matrix ** 2).mean(axis=0)), 0.1)
    matrix = matrix / scale
    weights = np.zeros(matrix.shape[1])
    for _ in range(150):
        odds = 1.0 / (1.0 + np.exp(np.clip(matrix @ weights, -40, 40)))
        gradient = -(matrix.T @ odds) / len(matrix) + penalty * weights
        weights -= 0.15 * gradient
    return weights / scale


def choose(scores, margin):
    best = int(scores.argmax())
    return best if margin is not None and scores[best] - scores[0] > margin else 0


def calibrate(rows, dataset, family):
    training = defaultdict(list)
    held = defaultdict(list)
    excluded = {}
    for row in rows:
        features, labels = describe(dataset, row, family, with_target=True)
        action = row["action"]
        if row["split"] == "train":
            training[action].extend(pair_differences(features, labels))
        else:
            held[action].append((features, labels))
            excluded[action] = set(row["excluded_actions"])

    baseline = {action: mean(labels[0] for _, labels in entries) for action, entries in held.items()}
    records = {}
    for objective, penalties in (("geometry", (None,)), ("pairwise", PENALTIES)):
        trials = []
        for penalty in penalties:
            if penalty is None:
                weights = None
            else:
                weights = {action: fit_ranker([pair for other, pairs in training.items()
                                               if other not in excluded[action] for pair in pairs], penalty)
                           for action in VALIDATION_ACTIONS}
            values = {
                action: [(geometry_score(feats) if weights is None else feats @ weights[action], labels)
                         for feats, labels in held[action]]
                for action in VALIDATION_ACTIONS
            }
            for margin in MARGINS:
                means = {action: mean(labels[choose(scores, margin)] for scores, labels in parts)
                         for action, parts in values.items()}
                trials.append({"penalty": penalty, "margin": margin, "iou_by_action": means,
                               "action_mean_iou": mean(means.values()),
                               "included_in_guarded_selection": all(means[action] >= baseline[action] - 1e-8
                                                                     for action in VALIDATION_ACTIONS)})
        guarded = [trial for trial in trials if trial["included_in_guarded_selection"]]
        records[objective] = {"trials": trials, "selected": max(guarded, key=lambda row: row["action_mean_iou"])}
    details = {
        action: {"baseline_iou": baseline[action], "frames": len(held[action]),
                 "excluded_training_actions": sorted(excluded[action]),
                 "training_pairs": sum(len(pairs) for other, pairs in training.items()
                                       if other not in excluded[action])}
        for action in VALIDATION_ACTIONS
    }
    return records, training, details


def export_chop(test, family, holdout, output, weights, margin):
    groups = defaultdict(list)
    for row in test:
        features = describe(holdout, row, family)
        scores = geometry_score(features) if weights is None else features @ weights
        selected = choose(scores, margin)
        groups[row["folder"]].append((row, selected))
    for case, rows in groups.items():
        base = image(holdout, case, "base")
        reference = image(holdout, case, "reference")
        path = holdout / case / "same_action-motion.json"
        motion = json.loads(path.read_text())
        for row, selected in rows:
            x, y, angle = row["candidates"][family][selected]
            profile = motion["frames"][row["index"]]
            profile.update(offset_px=[x, y], angle_degrees=angle)
        folder = output / case
        folder.mkdir(parents=True, exist_ok=True)
        overlay = render_equipment_atlas(base, reference, motion)
        overlay.save(folder / "equipment.png")
        Image.alpha_composite(base, overlay).save(folder / "composite.png")
        save_json(folder / "motion.json", motion)
    return groups


def score_chop(groups, family, holdout, output):
    results = {}
    for case, rows in groups.items():
        encoded = rgba(output / case / "equipment.png")
        reference = image(holdout, case, "reference")
        results[case] = []
        for row, selected in rows:
            truth = frame_image(holdout, row, "target")
            overlap = target_ious(placed_candidates(reference, tuple(row["grip"]), row["candidates"][family]), truth)
            actual = silhouette_iou(tile(encoded, row["index"], 0, row["size"]), truth)
            if abs(overlap[selected] - actual) > 1e-8:
                raise ValueError(f"{case} candidate score disagrees with exported equipment")
            results[case].append({"index": row["index"], "chosen_candidate": selected,
                                  "starting_iou": overlap[0], "selected_iou": actual,
                                  "best_candidate_iou": max(overlap), "selection_gap": max(overlap) - actual})
    frames = [row for rows in results.values() for row in rows]
    return {"by_case": results, "mean": {key: mean(row[key] for row in frames)
                                          for key in ("starting_iou", "selected_iou",
                                                      "best_candidate_iou", "selection_gap")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT)
    parser.add_argument("--prepare-only", action="store_true", help="Fit on authored data and freeze both policies.")
    args = parser.parse_args()
    proposal = json.loads((args.experiment / "proposal-summary.json").read_text())
    raw_bank = (args.experiment / "candidate-bank.json").read_bytes()
    if sha256(raw_bank).hexdigest() != proposal["candidate_bank_sha256"]:
        raise ValueError("The candidate bank differs from the one used in proposal validation")
    bank = json.loads(raw_bank)
    if sha256((args.dataset / "dataset.json").read_bytes()).hexdigest() != bank["dataset_manifest_sha256"]:
        raise ValueError("The candidate bank uses a different training manifest")
    family = proposal["selected_family"]
    records, pairs, details = calibrate(bank["corpus"], args.dataset, family)
    weights = {}
    for objective, record in records.items():
        setting = record["selected"]
        penalty = setting["penalty"]
        weights[objective] = None if penalty is None else fit_ranker(
            [pair for action_pairs in pairs.values() for pair in action_pairs], penalty)
        record["weights"] = None if weights[objective] is None else weights[objective].tolist()
    result = {"candidate_bank_sha256": proposal["candidate_bank_sha256"], "family": family,
              "folds": details, "features": FEATURES, "calibration": records}
    save_json(args.experiment / "selector-calibration.json", result)
    if args.prepare_only:
        return
    exports = {}
    for objective, record in records.items():
        output = args.experiment / objective
        exports[objective] = export_chop(bank["test"], family, args.holdout, output, weights[objective],
                                        record["selected"]["margin"])
    result["reserved_chop"] = {objective: score_chop(groups, family, args.holdout, args.experiment / objective)
                               for objective, groups in exports.items()}
    save_json(args.experiment / "selector-summary.json", result)
    print(json.dumps({objective: row["mean"] for objective, row in result["reserved_chop"].items()}, indent=2))


if __name__ == "__main__":
    main()
