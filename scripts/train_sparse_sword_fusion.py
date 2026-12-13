"""Fit framewise and temporal gates for blending guide predictions with sparse marks."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from equipment_fitter.data import rgba, save_json
from measure_grip_overlay_trial import ANCHORS, INPUT, SIZE, manual_blade_guides
from measure_mpfb_sword_keyframes import interpolate_cubic
from measure_mpfb_sword_visibility import blade_profile, landmarks
import train_mpfb_blade_basis as basis


ROOT = Path("runs")
OUTPUT = ROOT / "placement-training-plan" / "sparse-fusion"
MODES = ("framewise", "temporal")
FEATURES = 17
TRIALS = 28
SCALE = np.array([12, 12, 64, 64], dtype=np.float32)
GUIDE_KEYS = ("grip", "guard", "tip", "blade_edge", "blade_face")


def clip_from_renders(name):
    root = ROOT / f"mpfb-sword-{name}-inbetweens-3-384px-editor"
    poses = json.loads((root / "poses.json").read_text())["poses"][1:]
    folders = [root / "renders" / pose for pose in poses]
    return ([rgba(folder / "base.png") for folder in folders], [landmarks(folder, SIZE) for folder in folders],
            landmarks(root / "renders" / "neutral", SIZE))


def training_clips():
    root = basis.TRAIN_ROOT
    labels = json.loads((root / "labels.json").read_text())
    clips = defaultdict(list)
    for row in labels["frames"]:
        if "clip" in row:
            clips[row["body"], row["clip"]].append(row)
    groups = {"train": {name: clip_from_renders(name) for name in ("diagonal", "return-cut")},
              "validation": {}}
    for (body, clip), rows in clips.items():
        rows.sort(key=lambda row: row["time"])
        if len(rows) != 21 or [row["frame"] for row in rows[::4]] != list(ANCHORS):
            raise ValueError(f"{body} {clip} does not match the six-anchor protocol")
        guides = [{key: np.asarray(row[key]) * labels["size"] for key in GUIDE_KEYS} for row in rows]
        split = "train" if body == "short-heavy" else "validation"
        groups[split][f"{body}/{clip}"] = ([rgba(root / row["image"]) for row in rows], guides, guides[0])
    return groups


def features(priors, vectors, predictions, anchors):
    interpolated = np.column_stack((priors, vectors))
    difference = (predictions[:, :4] - interpolated) / SCALE
    time = np.arange(len(priors))
    mark_distance = np.abs(time[:, None] - np.asarray(anchors)[None, :]).min(axis=1)
    frame = np.column_stack((difference, vectors / 64, predictions[:, 4] / 8,
                             time / max(time[-1], 1), mark_distance / 4))
    previous = np.concatenate((difference[:1], difference[:-1]))
    following = np.concatenate((difference[1:], difference[-1:]))
    return np.column_stack((frame, previous, following)).astype(np.float32), interpolated


def simulated_trials(model, clips, seed):
    rng = np.random.default_rng(seed)
    columns = ([], [], [], [])
    for name, (images, guides, source) in clips.items():
        anchors = np.arange(0, len(images), 4)
        if len(images) != 21 or len(anchors) != 6:
            raise ValueError(f"{name} does not have 21 cels and six keyframes")
        kept = np.setdiff1d(np.arange(len(images)), anchors)
        grips = np.array([guide["grip"] for guide in guides])
        vectors = np.array([blade_profile(guide)[:, 0] for guide in guides])
        expected = np.column_stack((grips, vectors))
        for _ in range(TRIALS):
            drift = rng.normal(0, 4, size=2)
            marked_grips = grips[anchors] + drift + rng.normal(0, 3, size=(len(anchors), 2))
            actual = vectors[anchors]
            angle = np.arctan2(actual[:, 1], actual[:, 0]) + rng.normal(0, 0.26, size=len(anchors))
            length = np.linalg.norm(actual, axis=1) * np.exp(rng.normal(0, 0.23, size=len(anchors)))
            tips = marked_grips + length[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
            priors = np.array([interpolate_cubic(i, anchors, marked_grips) for i in range(len(images))])
            visual = manual_blade_guides(source, marked_grips, dict(zip(ANCHORS, tips, strict=True)),
                                         range(len(images)), anchors)
            predictions = basis.predict(model, images, priors)
            inputs, interpolated = features(priors, np.array([guide["tip"] for guide in visual.values()]),
                                            predictions, anchors)
            for column, values in zip(columns, (inputs, interpolated, predictions[:, :4], expected), strict=True):
                column.append(values[kept].astype(np.float32))
        print(f"Prepared {name}: {TRIALS} trials × {len(kept)} unmarked cels", flush=True)
    return tuple(torch.from_numpy(np.concatenate(column)) for column in columns)


def gate():
    model = nn.Sequential(nn.Linear(FEATURES, 48), nn.LayerNorm(48), nn.SiLU(),
                          nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 2))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def blend(model, inputs, interpolated, learned, mode):
    if mode == "framewise":
        inputs = torch.cat((inputs[:, :-8], torch.zeros_like(inputs[:, -8:])), dim=1)
    weight = model(inputs).sigmoid().repeat_interleave(2, dim=1)
    return torch.lerp(interpolated, learned, weight)


def loss(model, data, mode):
    inputs, interpolated, learned, expected = data
    error = blend(model, inputs, interpolated, learned, mode) - expected
    endpoint_error = error[:, :2] + error[:, 2:]
    return (F.smooth_l1_loss(error / torch.from_numpy(SCALE), torch.zeros_like(error), beta=0.15)
            + 0.5 * F.smooth_l1_loss(endpoint_error / 64, torch.zeros_like(endpoint_error), beta=0.15))


def fit(train, validation, steps, seed, mode):
    torch.manual_seed(seed)
    model = gate()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed)
    best_loss, best_weights, best_step = float("inf"), None, None
    for step in range(1, steps + 1):
        indices = torch.randint(len(train[0]), (96,), generator=generator)
        error = loss(model, tuple(value[indices] for value in train), mode)
        optimizer.zero_grad(set_to_none=True)
        error.backward()
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == steps:
            with torch.inference_mode():
                score = float(loss(model, validation, mode))
            if score < best_loss:
                best_loss, best_step = score, step
                best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_weights)
    print(f"{mode} seed {seed}: validation {best_loss:.4f} at step {best_step}", flush=True)
    return model.eval(), {"selected_step": best_step, "validation_loss": best_loss}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--basis-checkpoint", type=Path, default=basis.OUTPUT / "blade-basis.pt")
    args = parser.parse_args()
    if min(args.steps, args.threads) < 1:
        parser.error("--steps and --threads must be positive")
    torch.set_num_threads(args.threads)
    basis.OUTPUT = args.output
    args.output.mkdir(parents=True, exist_ok=True)
    base_model = basis.model_instance()
    base_model.load_state_dict(torch.load(args.basis_checkpoint, weights_only=True, map_location="cpu")["model"])
    base_model.eval()
    groups = training_clips()
    train = simulated_trials(base_model, groups["train"], 873)
    validation = simulated_trials(base_model, groups["validation"], 147)
    models, runs = {}, {}
    for mode in MODES:
        for seed in args.seeds:
            name = f"{mode}-{seed}"
            model, details = fit(train, validation, args.steps, seed, mode)
            models[name] = (mode, model)
            runs[name] = details
            torch.save({"mode": mode, "model": model.state_dict(), "seed": seed, **details}, args.output / f"{name}.pt")

    @torch.inference_mode()
    def fitted(priors, vectors, predictions, anchors):
        inputs, interpolated = features(priors, vectors, predictions, anchors)
        payload = tuple(torch.from_numpy(value.astype(np.float32))
                        for value in (inputs, interpolated, predictions[:, :4]))
        return {key: np.column_stack((blend(model, *payload, mode).numpy(), predictions[:, 4]))
                for key, (mode, model) in models.items()}

    marks = json.loads(INPUT.read_text())
    results = {motion: basis.evaluate(base_model, motion, annotations, extra_fit=fitted)
               for motion, annotations in marks.items()}
    pooled = basis.averages([row for rows in results.values() for row in rows])
    with args.basis_checkpoint.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    save_json(args.output / "comparison.json", {
        "basis_checkpoint_sha256": digest, "steps": args.steps, "training_clips": list(groups["train"]),
        "validation_clips": list(groups["validation"]), "training_examples": len(train[0]),
        "validation_examples": len(validation[0]), "training": runs, "pooled": pooled,
        "motions": {motion: {"mean": basis.averages(rows), "frames": rows} for motion, rows in results.items()},
    })
    print(json.dumps({method: scores["iou"] for method, scores in pooled.items()}, indent=2))


if __name__ == "__main__":
    main()
