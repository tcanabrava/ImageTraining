"""Train a paired head-pose estimator and compare planar and view-specific helmet fits."""

import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from equipment_fitter.data import rgba, save_json
from train_mpfb_headwear import DATA, ITEMS, overlap, preview, translated


PROJECTION = Path("runs/mpfb-headwear-projection-data")
REPLICATION = Path("runs/mpfb-headwear-projection-replication")
OUTPUT = Path("runs/mpfb-headwear-projection")
CROP = 64
POSITION_SCALE = 12.0
ANGLE_SCALE = np.pi / 6
FLIP_Y = np.diag((1, -1))


def angles_of(rotation):
    # R = Rz(roll) @ Rx(pitch) @ Ry(yaw) in camera coordinates.
    return np.array([np.arcsin(np.clip(rotation[2, 1], -1, 1)),
                     np.arctan2(-rotation[2, 0], rotation[2, 2]),
                     np.arctan2(-rotation[0, 1], rotation[1, 1])])


def head_crop(image, center):
    radius = max(6, round(max(image.size) * 0.15))
    x, y = np.floor(center).astype(int)
    # Most of the visible face sits below the marked crown.
    offset = round(radius * 0.30)
    patch = image.crop((x - radius, y - radius + offset, x + radius, y + radius + offset))
    patch = patch.resize((CROP, CROP), Image.Resampling.BILINEAR)
    alpha = np.asarray(patch.getchannel("A"))
    grayscale = np.asarray(patch.convert("L"), dtype=np.uint16) * alpha // 255
    return np.stack((grayscale.astype(np.uint8), alpha))


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["profile"], row["view"])].append(row)
    return {key: sorted(frames, key=lambda row: row["index"]) for key, frames in groups.items()}


def pairs(rows, count, rng):
    inputs, targets = [], []
    for frames in grouped(rows).values():
        images = [rgba(DATA / row["folder"] / "base.png") for row in frames]
        points = np.array([row["head"] for row in frames])
        rotations = np.array([row["rotation"] for row in frames])
        for _ in range(count):
            reference = 0 if rng.random() < 0.72 else rng.integers(len(frames))
            target = reference if rng.random() < 0.08 else rng.integers(len(frames))
            crop_center = points[reference] + rng.uniform(-5, 5, size=2)
            crops = [head_crop(images[i], crop_center) for i in (reference, target)]
            features = np.concatenate(crops)
            relative = rotations[target] @ rotations[reference].T
            goal = np.concatenate(((points[target] - points[reference]) / POSITION_SCALE, angles_of(relative) / ANGLE_SCALE))
            if rng.random() < 0.5:
                features = features[:, :, ::-1].copy()
                goal[[0, 3, 4]] *= -1
            inputs.append(features)
            targets.append(goal)
    return torch.from_numpy(np.stack(inputs)), torch.from_numpy(np.stack(targets)).float()


def model_instance():
    layers = []
    for in_channels, out_channels in ((4, 24), (24, 32), (32, 48), (48, 64)):
        layers.extend((nn.Conv2d(in_channels, out_channels, 3, padding=1, stride=2),
                       nn.GroupNorm(4, out_channels), nn.SiLU()))
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * (CROP // 16)**2, 96),
                         nn.SiLU(), nn.Linear(96, 5))


def pose_loss(prediction, target):
    error = F.smooth_l1_loss(prediction, target, beta=0.15, reduction="none")
    return error[:, :2].mean() + 0.65 * error[:, 2:].mean()


@torch.inference_mode()
def validation_loss(model, images, targets):
    errors = []
    for batch, target in zip(images.split(64), targets.split(64)):
        batch = batch.float() / 255
        neutral = torch.cat((batch[:, :2], batch[:, :2]), dim=1)
        errors.append((len(batch), pose_loss(model(batch) - model(neutral), target).item()))
    return sum(count * error for count, error in errors) / len(images)


def train(rows, steps, seed):
    rng = np.random.default_rng(seed)
    images, targets = pairs([row for row in rows if row["split"] == "train"], 480, rng)
    validation, expected = pairs([row for row in rows if row["split"] == "calibration"], 110, rng)
    model = model_instance()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.00015)
    best, checkpoint = float("inf"), None
    for step in range(1, steps + 1):
        indices = torch.randint(len(images), (48,))
        batch = images[indices].float() / 255
        batch[:, ::2] *= torch.empty((len(indices), 1, 1, 1)).uniform_(0.78, 1.22)
        loss = pose_loss(model(batch), targets[indices])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite head pose loss at step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == steps:
            error = validation_loss(model, validation, expected)
            if error < best:
                best = error
                checkpoint = {"state": {key: value.detach().clone() for key, value in model.state_dict().items()},
                              "step": step, "steps": steps, "train_pairs": len(images),
                              "calibration_pairs": len(validation), "calibration_loss": error, "seed": seed}
            print(f"step {step}: loss {loss.item():.4f}, calibration loss {error:.4f}", flush=True)
    return checkpoint


@torch.inference_mode()
def predict(models, images, center, augmented=False):
    offsets = [(0, 0), (-3, 0), (3, 0), (0, -3), (0, 3)] if augmented else [(0, 0)]
    predictions = []
    for offset in offsets:
        crops = torch.from_numpy(np.stack([head_crop(image, center + offset) for image in images])).float() / 255
        batch = torch.cat((crops[:1].expand_as(crops), crops), dim=1)
        for model in models:
            estimate = model(batch).numpy()
            predictions.append(estimate - estimate[0])
            if augmented:
                mirrored = model(batch.flip((-1,))).numpy()
                mirrored[:, (0, 3, 4)] *= -1
                predictions.append(mirrored - mirrored[0])
    relative = np.mean(predictions, axis=0)
    return center + relative[:, :2] * POSITION_SCALE, relative[:, 2:] * ANGLE_SCALE


def roll_matrix(roll):
    cosine, sine = np.cos(roll), np.sin(roll)
    return np.array([[cosine, sine], [-sine, cosine]])


def image_plane(pitch, yaw):
    # Upper-left block of Rx(pitch) @ Ry(yaw), with image Y pointing down.
    return np.array([[np.cos(yaw), 0.0], [-np.sin(pitch) * np.sin(yaw), np.cos(pitch)]])


def warp(sprite, source, target, matrix):
    inverse = np.linalg.inv(matrix)
    offset = source - inverse @ target
    numbers = np.column_stack((inverse, offset)).ravel().tolist()
    return sprite.transform(sprite.size, Image.Transform.AFFINE, numbers, Image.Resampling.BICUBIC)


@lru_cache(maxsize=256)
def bank_reference(projection_root, render_root, profile, view, item, pitch, yaw):
    if pitch == yaw == 0:
        return rgba(render_root / profile / view / "000" / f"{item}.png")
    return rgba(projection_root / "bank" / profile / view / f"{item}-{pitch}-{yaw}.png")


def bank_fit(reference, source, target, angles, available, correct_plane=False):
    pitch, yaw, roll = angles
    pitch_degrees, yaw_degrees = np.degrees((pitch, yaw))
    chosen_pitch, chosen_yaw = min(available, key=lambda view: (view[0] - pitch_degrees)**2 + (view[1] - yaw_degrees)**2)
    sprite = reference(chosen_pitch, chosen_yaw)
    matrix = roll_matrix(roll)
    if correct_plane:
        reference = image_plane(*np.radians((chosen_pitch, chosen_yaw)))
        matrix = matrix @ image_plane(pitch, yaw) @ np.linalg.inv(reference)
    return warp(sprite, source, target, matrix)


def evaluate(payload, model=None, ensemble=None, *, projection_root=PROJECTION, render_root=DATA, review=OUTPUT):
    banks = {
        "dense": list(product(payload["bank_pitches"], payload["bank_yaws"])),
        "nine": list(product((-26, 0, 26), (-32, 0, 32))),
        "five": [(0, 0), (-26, 0), (26, 0), (0, -32), (0, 32)],
    }
    scores = []
    for (profile, view), frames in grouped([row for row in payload["frames"] if row["split"] == "test"]).items():
        images = [rgba(render_root / row["folder"] / "base.png") for row in frames]
        points = np.array([row["head"] for row in frames])
        rotations = np.array([row["rotation"] for row in frames])
        poses = np.array([angles_of(rotation) for rotation in rotations])
        source = points[0]
        if model is not None:
            learned_points, learned_poses = predict([model], images, source)
            augmented_points, augmented_poses = predict([model], images, source, augmented=True)
            if ensemble is not None:
                ensemble_points, ensemble_poses = predict([model, ensemble], images, source, augmented=True)
        for item in ITEMS:
            def reference(pitch, yaw):
                return bank_reference(projection_root, render_root, profile, view, item, pitch, yaw)

            neutral = reference(0, 0)
            for index, row in enumerate(frames[1:], 1):
                point, angles = points[index], poses[index]
                target = rgba(render_root / row["folder"] / f"{item}.png")
                planar = FLIP_Y @ rotations[index, :2, :2] @ FLIP_Y
                fits = {
                    "rig_translation": translated(neutral, point - source),
                    "rig_roll": warp(neutral, source, point, roll_matrix(angles[2])),
                    "rig_affine": warp(neutral, source, point, planar),
                    "rig_bank": bank_fit(reference, source, point, angles, banks["dense"]),
                    "rig_nine_views": bank_fit(reference, source, point, angles, banks["nine"]),
                    "rig_five_views": bank_fit(reference, source, point, angles, banks["five"]),
                    "rig_planar_nine_views": bank_fit(reference, source, point, angles, banks["nine"], correct_plane=True),
                }
                record = {"profile": profile, "view": view, "index": index, "item": item,
                          "angles_degrees": np.degrees(angles).tolist()}
                if model is not None:
                    estimate, orientation = learned_points[index], learned_poses[index]
                    fits.update({
                        "learned_translation": translated(neutral, estimate - source),
                        "learned_roll": warp(neutral, source, estimate, roll_matrix(orientation[2])),
                        "learned_bank": bank_fit(reference, source, estimate, orientation, banks["dense"]),
                        "learned_nine_views": bank_fit(reference, source, estimate, orientation, banks["nine"]),
                        "learned_five_views": bank_fit(reference, source, estimate, orientation, banks["five"]),
                        "rig_point_learned_pose": bank_fit(reference, source, point, orientation, banks["dense"]),
                        "learned_point_rig_pose": bank_fit(reference, source, estimate, angles, banks["dense"]),
                        "augmented_roll": warp(neutral, source, augmented_points[index], roll_matrix(augmented_poses[index, 2])),
                        "augmented_bank": bank_fit(reference, source, augmented_points[index], augmented_poses[index], banks["dense"]),
                        "augmented_nine_views": bank_fit(reference, source, augmented_points[index], augmented_poses[index], banks["nine"]),
                        "augmented_five_views": bank_fit(reference, source, augmented_points[index], augmented_poses[index], banks["five"]),
                    })
                    if ensemble is not None:
                        fits["ensemble_bank"] = bank_fit(reference, source, ensemble_points[index], ensemble_poses[index], banks["dense"])
                        fits["ensemble_nine_views"] = bank_fit(reference, source, ensemble_points[index], ensemble_poses[index], banks["nine"])
                        fits["ensemble_five_views"] = bank_fit(reference, source, ensemble_points[index], ensemble_poses[index], banks["five"])
                    difference = orientation - angles
                    record["point_error_pixels"] = float(np.linalg.norm(estimate - point))
                    record["pose_error_degrees"] = np.abs(np.degrees(np.arctan2(np.sin(difference), np.cos(difference)))).tolist()
                record["iou"] = {name: overlap(layer, target) for name, layer in fits.items()}
                scores.append(record)
                if model is not None and view == "front" and index == 4 and item == "helmet-flared":
                    out = review / profile
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "base.png").write_bytes((render_root / row["folder"] / "base.png").read_bytes())
                    for label, layer in fits.items():
                        layer.save(out / f"{label}.png")
                    target.save(out / "target.png")
                    preview(out, images[index], [("Exact translation", fits["rig_translation"]),
                                                 ("Predicted pose, five views", fits["augmented_five_views"]),
                                                 ("Predicted pose, 49 views", fits.get("ensemble_bank", fits["augmented_bank"])),
                                                 ("Rendered target", target)])
    return scores


def means(scores):
    return {name: mean(row["iou"][name] for row in scores) for name in scores[0]["iou"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=6259)
    parser.add_argument("--ensemble-seed", type=int, help="Also average predictions with this saved model seed.")
    parser.add_argument("--replication", action="store_true", help="Use the two reserved render-only profiles.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rig-only", action="store_true", help="Measure accurate pose inputs without model training.")
    mode.add_argument("--evaluate-only", action="store_true", help="Score using the saved head-pose checkpoint.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.replication and not (args.evaluate_only or args.rig_only):
        parser.error("Replication only supports --evaluate-only or --rig-only.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    projection_root = REPLICATION if args.replication else PROJECTION
    render_root = REPLICATION / "renders" if args.replication else DATA
    payload = json.loads((projection_root / "labels.json").read_text())
    OUTPUT.mkdir(exist_ok=True)
    checkpoint_path = OUTPUT / ("head-pose.pt" if args.seed == 6259 else f"head-pose-{args.seed}.pt")
    checkpoint, model = None, None
    if not args.rig_only:
        if args.evaluate_only:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        else:
            checkpoint = train(payload["frames"], args.steps, args.seed)
            torch.save(checkpoint, checkpoint_path)
        model = model_instance()
        model.load_state_dict(checkpoint["state"])
        model.eval()
    ensemble = None
    if model is not None and args.ensemble_seed is not None:
        extra = torch.load(OUTPUT / f"head-pose-{args.ensemble_seed}.pt", map_location="cpu", weights_only=True)
        ensemble = model_instance()
        ensemble.load_state_dict(extra["state"])
        ensemble.eval()
    review = OUTPUT / "replication" if args.replication else OUTPUT if args.seed == 6259 else OUTPUT / f"seed-{args.seed}"
    scores = evaluate(payload, model, ensemble, projection_root=projection_root, render_root=render_root, review=review)
    report = {
        "scope": "One neutral base and item reference per facing. The bank adds headwear views at fixed pitch/yaw "
                 "offsets, chosen by projected pose or by a model trained on disjoint bodies. Equipment is unoccluded.",
        "evaluation_set": "reserved bodies and poses" if args.replication else "existing headwear test bodies and poses",
        "bank_pitches": payload["bank_pitches"], "bank_yaws": payload["bank_yaws"],
        "compact_banks": "Nine views with pitch offsets of -26, 0, 26 and yaw offsets of -32, 0, 32 degrees. "
                         "The five-view subset includes neutral and views offset on only one axis. "
                         "Use the nearest view and rotate in the image plane. The planar variant also applies "
                         "a projected affine adjustment for the residual pitch and yaw.",
        "training": {key: value for key, value in checkpoint.items() if key != "state"} if checkpoint else None,
        "augmentation": "The later analysis averages mirrored inputs and five crop centers at three-pixel offsets. "
                        "The ensemble also averages a second independently seeded training run.",
        "ensemble_seed": args.ensemble_seed,
        "mean": means(scores),
        "by_item": {name: means([row for row in scores if row["item"] == name]) for name in ITEMS},
        "by_profile": {name: means([row for row in scores if row["profile"] == name])
                       for name in sorted({row["profile"] for row in scores})},
        "scores": scores,
    }
    if model is not None:
        report["estimation_error"] = {"mean_point_pixels": mean(row["point_error_pixels"] for row in scores),
            "mean_degrees_pitch_yaw_roll": np.mean([row["pose_error_degrees"] for row in scores], axis=0).tolist()}
    report_name = "rig-comparison.json" if args.rig_only else (
        "comparison.json" if args.seed == 6259 else f"comparison-{args.seed}.json")
    if args.replication:
        report_name = "replication-" + report_name
    save_json(OUTPUT / report_name, report)
    print(json.dumps(report["mean"], indent=2), flush=True)


if __name__ == "__main__":
    main()
