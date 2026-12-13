"""Learn the screen-space grip and blade geometry from a local clean-body crop."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from equipment_fitter.data import rgba, save_json
from measure_grip_overlay_trial import ANCHORS, INPUT, SIZE, manual_blade_guides, save_review
from measure_mpfb_sword_anchor_density import alpha_mask, mask_iou
from measure_mpfb_sword_keyframes import interpolate_cubic
from measure_mpfb_sword_visibility import apply_visibility, blade_profile, landmarks, warp_profile


TRAIN_ROOT = Path("runs/mpfb-blade-basis-training")
OUTPUT = Path("runs/mpfb-blade-basis")
CROP = 96
PADDING = 24
OFFSET_SCALE = 12
LENGTH_SCALE = 64
WIDTH_SCALE = 8


def model_instance():
    layers = []
    for in_channels, out_channels in ((2, 16), (16, 24), (24, 40), (40, 48)):
        layers.extend((nn.Conv2d(in_channels, out_channels, 5 if in_channels == 2 else 3,
                                 stride=2, padding=2 if in_channels == 2 else 1),
                       nn.GroupNorm(4, out_channels), nn.SiLU()))
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(48 * (CROP // 16)**2, 128),
                         nn.SiLU(), nn.Linear(128, 5))


def image_crop(image, center, size=CROP):
    x, y = np.floor(center).astype(int) - size // 2
    crop = image.crop((x, y, x + size, y + size))
    alpha = np.asarray(crop.getchannel("A"))
    # Keep shading and silhouette separately, with transparent pixels zeroed.
    gray = np.asarray(crop.convert("L"), dtype=np.uint16) * alpha // 255
    return np.stack((gray.astype(np.uint8), alpha))


def training_examples():
    content = json.loads((TRAIN_ROOT / "labels.json").read_text())
    if content["size"] != SIZE[0]:
        raise ValueError(f"Expected a {SIZE[0]} px blade-basis training set.")
    sets = {"train": [], "calibration": []}
    for row in content["frames"]:
        guide = {name: np.asarray(row[name]) * SIZE[0]
                 for name in ("grip", "guard", "tip", "blade_edge", "blade_face")}
        grip = guide["grip"]
        basis = blade_profile(guide)
        width = np.linalg.norm(basis[:, 1])
        target = [*(basis[:, 0] / LENGTH_SCALE), np.log(width / WIDTH_SCALE)]
        patch = image_crop(rgba(TRAIN_ROOT / row["image"]), grip, CROP + 2 * PADDING)
        sets[row["split"]].append((patch, grip - np.floor(grip), target))
    return sets, content["body_profiles"]


def encode_batch(examples, jitter):
    images, targets = [], []
    for (patch, subpixel, basis), shift in zip(examples, jitter):
        dx, dy = np.floor(subpixel + shift).astype(int)
        x, y = PADDING + dx, PADDING + dy
        images.append(patch[:, y:y + CROP, x:x + CROP])
        targets.append([*((subpixel - [dx, dy]) / OFFSET_SCALE), *basis])
    return torch.from_numpy(np.stack(images)).float() / 255, torch.tensor(targets, dtype=torch.float32)


def geometry_loss(prediction, target):
    terms = F.smooth_l1_loss(prediction, target, reduction="none", beta=0.15)
    return (0.7 * terms[:, :2].mean() + terms[:, 2:4].mean() + 0.25 * terms[:, 4].mean())


def train(model, examples, validation, steps):
    rng = np.random.default_rng(42)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.00015)
    validation_rng = np.random.default_rng(2027)
    validation_batch, expected = encode_batch(validation, np.clip(validation_rng.normal(0, 6, (len(validation), 2)), -20, 20))
    best_loss, best_weights, best_step = float("inf"), None, None
    for step in range(1, steps + 1):
        indices = rng.integers(len(examples), size=32)
        spread = rng.choice((0., 3., 7., 13.), size=(32, 1), p=(0.10, 0.35, 0.40, 0.15))
        jitter = np.clip(rng.normal(size=(32, 2)) * spread, -22, 22)
        images, targets = encode_batch([examples[index] for index in indices], jitter)
        images[:, :1] *= torch.from_numpy(rng.uniform(0.78, 1.22, size=(32, 1, 1, 1))).float()
        loss = geometry_loss(model(images), targets)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == steps:
            with torch.inference_mode():
                val = geometry_loss(model(validation_batch), expected).item()
            if val < best_loss:
                best_loss = val
                best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
                best_step = step
            print(f"step {step:4d}: training loss {loss.item():.4f}, calibration loss {val:.4f}", flush=True)
    model.load_state_dict(best_weights)
    return {"selected_step": best_step, "calibration_loss": best_loss}


def predicted_guide(vector, width):
    length = max(float(np.linalg.norm(vector)), 1.0)
    normal = np.array([-vector[1], vector[0]]) / length if length > 1 else np.array([0., 1.])
    return {"guard": np.zeros(2), "tip": vector if length > 1 else np.array([1., 0.]),
            "blade_edge": width * normal, "blade_face": np.zeros(2)}


@torch.inference_mode()
def predict(model, images, priors):
    crops = torch.from_numpy(np.stack([image_crop(image, prior) for image, prior in zip(images, priors)])).float() / 255
    raw = model(crops).numpy()
    grips = np.floor(priors) + raw[:, :2] * OFFSET_SCALE
    vectors = raw[:, 2:4] * LENGTH_SCALE
    widths = WIDTH_SCALE * np.exp(np.clip(raw[:, 4], -2, 1.4))
    return np.column_stack((grips, vectors, widths))


def smooth_trajectory(predictions):
    smoothed = predictions.copy()
    smoothed[1:-1] = (predictions[:-2] + 2 * predictions[1:-1] + predictions[2:]) / 4
    return smoothed


def frame_scores(layer, mask, grip, guide, truth):
    a = guide["tip"] - guide["guard"]
    b = truth["tip"] - truth["guard"]
    angle = np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], np.dot(a, b)))
    return {"iou": mask_iou(layer, mask), "grip_pixels": float(np.linalg.norm(grip - truth["grip"])),
            "angle_degrees": abs(float(angle)), "length_pixels": abs(float(np.linalg.norm(a) - np.linalg.norm(b)))}


def evaluate(model, motion, marks, *, extra_fit=None):
    root = Path(f"runs/mpfb-sword-{motion}-inbetweens-3-384px-editor")
    renders = root / "renders"
    frames = json.loads((root / "poses.json").read_text())["poses"][1:]
    indices = [index for index, frame in enumerate(frames) if frame not in ANCHORS]
    times = np.array([frames.index(frame) for frame in ANCHORS])
    anchors = np.array([marks["grips"][frame] for frame in ANCHORS])
    priors = np.array([interpolate_cubic(index, times, anchors) for index in range(len(frames))])
    images = [rgba(renders / frame / "base.png") for frame in frames]
    neutral = renders / "neutral"
    reference = rgba(neutral / "unoccluded-reference.png")
    source = landmarks(neutral, SIZE)
    visual = manual_blade_guides(source, anchors, marks["blade_tips"], frames, times)
    predictions = predict(model, images, priors)
    smoothed = smooth_trajectory(predictions)
    alternatives = {}
    if extra_fit is not None:
        visual_vectors = np.array([visual[name]["tip"] for name in frames])
        alternatives = extra_fit(priors, visual_vectors, predictions, times)
    rows = []
    for index in indices:
        frame = frames[index]
        prior = priors[index]
        grip, learned = predictions[index, :2], predicted_guide(predictions[index, 2:4], predictions[index, 4])
        smooth_grip, smooth_guide = smoothed[index, :2], predicted_guide(smoothed[index, 2:4], smoothed[index, 4])
        folder = renders / frame
        truth = landmarks(folder, SIZE)
        target = apply_visibility(rgba(folder / "unoccluded-equipment.png"), np.load(folder / "body-visibility.npy"))
        mask = alpha_mask(target)
        fits = {
            "visual": (prior, visual[frame]),
            "learned_blade": (prior, learned),
            "learned_fit": (grip, learned),
            "blended_grip": ((grip + prior) / 2, learned),
            "smoothed_fit": (smooth_grip, smooth_guide),
            "blender_guides": (truth["grip"], truth),
        }
        for key, alternative in alternatives.items():
            point, vector, width = alternative[index, :2], alternative[index, 2:4], alternative[index, 4]
            fits[key] = (point, predicted_guide(vector, width))
        layers = {key: warp_profile(reference, source, guide, point) for key, (point, guide) in fits.items()}
        scores = {key: frame_scores(layers[key], mask, point, guide, truth) for key, (point, guide) in fits.items()}
        out = OUTPUT / motion / frame
        out.mkdir(parents=True, exist_ok=True)
        (out / "base.png").write_bytes((folder / "base.png").read_bytes())
        for key in ("visual", "learned_fit", "learned_blade", "blended_grip", "smoothed_fit"):
            layers[key].save(out / f"{key}.png")
        for name in alternatives:
            layers[name].save(out / f"{name}-equipment.png")
        target.save(out / "target.png")
        if frame == "start-to-mid-2":
            save_review(OUTPUT / motion, images[index], (
                ("visual", "Six visual marks", layers["visual"]),
                ("learned_blade", "Learned blade, same grip", layers["learned_blade"]),
                ("learned_fit", "Learned grip and blade", layers["learned_fit"]),
                ("smoothed_fit", "Smoothed over three frames", layers["smoothed_fit"]),
                ("target", "Blender target", target),
            ), "preview.png")
        rows.append({"frame": frame, "scores": scores})
    return rows


def averages(rows):
    first = rows[0]["scores"]
    return {variant: {metric: mean(row["scores"][variant][metric] for row in rows) for metric in first[variant]}
            for variant in first}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--evaluate-only", action="store_true", help="Score the saved checkpoint without retraining.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    datasets, bodies = training_examples()
    model = model_instance()
    checkpoint_path = OUTPUT / "blade-basis.pt"
    if args.evaluate_only:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        training = {key: checkpoint[key] for key in ("selected_step", "calibration_loss")}
        steps = checkpoint.get("steps", args.steps)
    else:
        training = train(model, datasets["train"], datasets["calibration"], args.steps)
        steps = args.steps
        OUTPUT.mkdir(exist_ok=True)
        torch.save({"model": model.state_dict(), "crop": CROP, "steps": steps, **training}, checkpoint_path)
    marks = json.loads(INPUT.read_text())
    results = {motion: evaluate(model.eval(), motion, annotations) for motion, annotations in marks.items()}
    report = {
        "scope": "Native-resolution synthetic clean bodies. Train on five body profiles and choose the checkpoint "
                 "on simulated noisy crops from two calibration profiles. Score the same 15 unmarked frames from "
                 "each previous trial motion using its visual grip interpolation as the only model placement input.",
        "model": "A 96 px grayscale and alpha crop predicts grip offset, projected blade vector, and blade width.",
        "training_examples": len(datasets["train"]),
        "calibration_examples": len(datasets["calibration"]),
        "body_profiles": bodies,
        "steps": steps,
        "smoothing": "Average absolute image-space grip, blade vector, and width using three neighboring frames "
                     "with weights 1:2:1. This was tried after seeing the first fit results.",
        **training,
        "pooled": averages([row for rows in results.values() for row in rows]),
        "motions": {motion: {"mean": averages(rows), "frames": rows} for motion, rows in results.items()},
    }
    save_json(OUTPUT / "comparison.json", report)
    print(json.dumps({key: value["mean"] for key, value in report["motions"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
