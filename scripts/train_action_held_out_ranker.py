"""Calibrate placement rankers on actions excluded from their fitting data."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from equipment_fitter.data import rgba, save_json
from measure_lpc_tool_swing import fit_silhouette, tile
from train_authored_pose_ranker import (
    CONFIG, DATASET, HOLDOUT, MARGINS, candidate_grid, evaluate, model_inputs,
    model_instance, placed_candidates, predict, select, target_ious,
)


OUTPUT = Path("runs/mana-world-action-held-out")
VALIDATION_ACTIONS = ("attack", "attack_2hand", "walk")
OBJECTIVES = ("absolute", "relative")
SEEDS = (42, 43)


@dataclass(frozen=True)
class Correspondence:
    item: str
    split: str
    action: str
    view: str
    phase: int
    body_hash: str
    clean: Image.Image
    reference: Image.Image
    target: Image.Image

    @property
    def track_key(self):
        return self.action, self.view, self.phase


def load_frames(dataset):
    source = json.loads((dataset / "dataset.json").read_text())
    frames = []
    for clip in source["clips"]:
        base, reference, target = [rgba(dataset / clip["folder"] / f"{name}.png")
                                   for name in ("base", "reference", "target")]
        for index, info in enumerate(clip["frames"]):
            clean, gear = [tile(atlas, index, 0, source["canvas"]) for atlas in (base, target)]
            frames.append(Correspondence(clip["item"], clip["split"], clip["action"], clip["view"],
                                         info["phase"], info["body_sha256"], clean, reference, gear))
    reserved_hashes = set(source["excluded_clean_body_hashes"])
    if any(frame.action == source["excluded_action"] or frame.item in source["excluded_items"]
           or frame.body_hash in reserved_hashes or
           sha256(frame.clean.tobytes()).hexdigest() != frame.body_hash for frame in frames):
        raise ValueError("Correspondence manifest disagrees with the images or the reserved test")
    return frames


def labeled_candidates(frame, grip, poses):
    images = list(placed_candidates(frame.reference, grip, poses))
    inputs = model_inputs(frame.clean, images)
    labels = torch.tensor(target_ious(images, frame.target), dtype=torch.float32)
    return inputs, labels


def stack(pairs):
    return tuple(torch.stack(entries) for entries in zip(*pairs, strict=True))


def prepare(frames, manifest):
    training = [frame for frame in frames if frame.split == "train"]
    validation = [frame for frame in frames if frame.split == "validation"]
    if {frame.item for frame in training} & {frame.item for frame in validation}:
        raise ValueError("Validation designs overlap with the training designs")
    grip = tuple(manifest["training_reference_grip_px"])
    valid = np.ones(training[0].target.size[::-1], dtype=bool)
    rng = np.random.default_rng(manifest["training_seed"])
    zero_centered = candidate_grid(manifest, (0, 0, 0))
    count = manifest["training_candidates_per_frame"]
    tracks = defaultdict(dict)
    training_pairs = []
    for frame in training:
        fitted = fit_silhouette([("stand", frame.reference)], frame.target, valid, grip)["pose"]
        tracks[frame.track_key][frame.item] = fitted
        # Perturb the fit to simulate an imperfect starting pose. Using grid
        # offsets keeps the proposal distances comparable to inference.
        starting = fitted + zero_centered[rng.integers(len(zero_centered))]
        candidates = candidate_grid(manifest, starting)
        subset = [0, *rng.choice(np.arange(1, len(candidates)), count - 1, replace=False)]
        training_pairs.append(labeled_candidates(frame, grip, candidates[subset]))
    full_inputs, full_labels = stack(training_pairs)

    # Keep equivalent actions (pixel-identical body frames) out of the fold
    # as well. A donor silhouette from the action is available at inference,
    # as in the chop test, and is excluded from fitting the fold model.
    folds = {}
    for action in VALIDATION_ACTIONS:
        selected = [frame for frame in validation if frame.action == action]
        action_hashes = {frame.body_hash for frame in frames if frame.action == action}
        excluded = {frame.action for frame in frames if frame.body_hash in action_hashes} | {action}
        indices = torch.tensor([index for index, frame in enumerate(training) if frame.action not in excluded])
        pairs, donor_items = [], set()
        for frame in selected:
            track = tracks[frame.track_key]
            donor = min(track)
            donor_items.add(donor)
            pairs.append(labeled_candidates(frame, grip, candidate_grid(manifest, track[donor])))
        inputs, labels = stack(pairs)
        folds[action] = (indices, inputs, labels, {
            "excluded_training_actions": sorted(excluded),
            "training_frames": len(indices),
            "validation_frames": len(selected),
            "validation_items": sorted({frame.item for frame in selected}),
            "donor_items": sorted(donor_items),
            "baseline_iou": float(labels[:, 0].mean()),
            "candidate_oracle_iou": float(labels.amax(dim=1).mean()),
        })
    return (full_inputs, full_labels), folds


def train(data, indices, objective, seed, checkpoints):
    torch.manual_seed(seed)
    model = model_instance()
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    inputs, labels = data
    for step in range(1, checkpoints[-1] + 1):
        rows = indices[torch.randint(len(indices), (16,), generator=rng)]
        other = torch.randint(1, labels.shape[1], (16,), generator=rng)
        choices = torch.stack((torch.zeros_like(other), other), dim=1)
        pairs = inputs[rows[:, None], choices]
        truth = labels[rows[:, None], choices]
        scores = model(pairs.flatten(0, 1).float() / 255).reshape_as(truth)
        if objective == "relative":
            scores = scores[:, 1] - scores[:, 0]
            truth = truth[:, 1] - truth[:, 0]
        loss = F.smooth_l1_loss(scores, truth, beta=0.15)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in checkpoints:
            yield step, model.eval()
            model.train()


def validate(model, inputs, labels):
    scores = predict(model, inputs.flatten(0, 1)).reshape_as(labels)
    return {str(margin): float(labels.gather(1, select(scores, margin)).mean()) for margin in MARGINS}


def select_calibration(trace, fold_records, checkpoints):
    calibrations = []
    baseline = {action: row["baseline_iou"] for action, row in fold_records.items()}
    for step in checkpoints:
        for margin in reversed(MARGINS):
            by_action = {action: mean(seed[str(step)][str(margin)] for seed in evaluations.values())
                         for action, evaluations in trace.items()}
            calibrations.append({"step": step, "margin": margin, "validation_iou": by_action,
                                 "mean_validation_iou": mean(by_action.values()),
                                 "all_actions_at_least_baseline": all(
                                     by_action[action] >= baseline[action] - 1e-7 for action in by_action)})
    pooled = max(calibrations, key=lambda row: row["mean_validation_iou"])
    guarded = max((row for row in calibrations if row["all_actions_at_least_baseline"]),
                  key=lambda row: row["mean_validation_iou"])
    return {"pooled": pooled, "guarded": guarded}


def cross_validate(data, folds, checkpoints):
    records = {action: fold[3] for action, fold in folds.items()}
    results = {}
    for objective in OBJECTIVES:
        trace = {}
        for action, (indices, inputs, labels, _) in folds.items():
            trace[action] = {}
            for seed in SEEDS:
                trace[action][str(seed)] = {
                    str(step): validate(model, inputs, labels)
                    for step, model in train(data, indices, objective, seed, checkpoints)}
            print(f"{objective}, held-out {action}: completed both seeds", flush=True)
        results[objective] = {"trace": trace, "selected": select_calibration(trace, records, checkpoints)}
    return records, results


def final_evaluation(data, objective, selected, manifest, holdout, output):
    steps = sorted({row["step"] for row in selected.values()})
    indices = torch.arange(len(data[0]))
    results = {policy: {} for policy in selected}
    for seed in SEEDS:
        for step, model in train(data, indices, objective, seed, steps):
            folder = output / objective / str(seed)
            folder.mkdir(parents=True, exist_ok=True)
            checkpoint = folder / f"ranker-{step}.pt"
            torch.save(model.state_dict(), checkpoint)
            checkpoint_hash = sha256(checkpoint.read_bytes()).hexdigest()
            for policy, setting in selected.items():
                if setting["step"] != step:
                    continue
                cases = evaluate(model, manifest, setting["margin"], holdout, folder / policy)
                frames = [row for rows in cases.values() for row in rows]
                results[policy][str(seed)] = {
                    "checkpoint_sha256": checkpoint_hash,
                    "scored_frames": len(frames),
                    "mean_iou": {key: mean(row[key] for row in frames)
                                 for key in ("baseline_iou", "ranked_iou", "candidate_search_iou")},
                    "changed": sum(row["candidate_changed"] for row in frames),
                    "improved": sum(row["ranked_iou"] > row["baseline_iou"] + 1e-8 for row in frames),
                    "worsened": sum(row["ranked_iou"] < row["baseline_iou"] - 1e-8 for row in frames),
                    "frames": cases,
                }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    manifest = json.loads(args.config.read_text())
    data, folds = prepare(load_frames(args.dataset), manifest)
    checkpoints = (100, 200, 350, 500)
    records, calibration = cross_validate(data, folds, checkpoints)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"folds": records, "checkpoints": checkpoints, "seeds": SEEDS, "calibration": calibration}
    save_json(args.output / "calibration.json", report)
    report["reserved_chop"] = {}
    for objective, result in calibration.items():
        report["reserved_chop"][objective] = final_evaluation(
            data, objective, result["selected"], manifest, args.holdout, args.output)
    save_json(args.output / "summary.json", report)
    for objective, policies in report["reserved_chop"].items():
        for policy, seeds in policies.items():
            score = mean(row["mean_iou"]["ranked_iou"] for row in seeds.values())
            print(f"{objective}, {policy} policy: reserved chop IoU {score:.4f}")


if __name__ == "__main__":
    main()
