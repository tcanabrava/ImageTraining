"""Train a hand-grip heatmap from clean images and test it on held-out swings."""
import argparse
import json
from itertools import chain
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from equipment_fitter.data import rgba, save_json
from equipment_fitter.model import EquipmentUNet
from equipment_fitter.tensors import image_tensor
from measure_mpfb_sword_anchor_density import LAYOUTS, alpha_mask, mask_iou
from measure_mpfb_sword_keyframes import interpolate_cubic
from measure_mpfb_sword_visibility import landmarks, warp_profile
from train_mpfb_sword_refiner import MOTIONS, TEST_STYLE, export_layers, premultiply

TRAIN_ROOT = Path("runs/mpfb-grip-training")
ROOT = Path("runs/mpfb-grip-heatmap")
CROP = 40
WIDTH = 8
LABEL_SIGMA = 0.9
SEARCH_RADIUS = 9.0
GRID_Y, GRID_X = torch.meshgrid(torch.arange(CROP) + 0.5, torch.arange(CROP) + 0.5, indexing="ij")
GRID = torch.stack((GRID_X, GRID_Y))


def crop_input(base, prior):
    origin = np.rint(prior).astype(int) - CROP // 2
    x, y = origin.tolist()
    image = premultiply(image_tensor(base.crop((x, y, x + CROP, y + CROP))))
    center = torch.tensor(prior - origin, dtype=torch.float32)
    squared_distance = (GRID - center[:, None, None]).square().sum(dim=0)
    prior_map = (-squared_distance / (2 * 3.0**2)).exp()
    return torch.cat((image, prior_map[None])), origin, squared_distance <= SEARCH_RADIUS**2


def model_instance():
    return EquipmentUNet(WIDTH, output_channels=1, input_channels=5)


def training_data():
    metadata = json.loads((TRAIN_ROOT / "labels.json").read_text())
    frames = [(rgba(TRAIN_ROOT / frame["image"]), np.array(frame["grip"]) * metadata["size"])
              for frame in metadata["frames"]]
    return frames, metadata["body_profiles"]


def disk_noise(rng, radius):
    angle = rng.uniform(0, 2 * np.pi)
    return radius * np.sqrt(rng.uniform()) * np.array([np.cos(angle), np.sin(angle)])


def training_batch(frames, rng):
    condition, target, windows = [], [], []
    for index in rng.integers(len(frames), size=8):
        base, grip = frames[index]
        prior = grip + disk_noise(rng, rng.choice((0.0, 1.0, 3.0, 8.0), p=(0.10, 0.22, 0.34, 0.34)))
        model_input, origin, window = crop_input(base, prior)
        center = torch.tensor(grip - origin, dtype=torch.float32)
        logits = -(GRID - center[:, None, None]).square().sum(dim=0) / (2 * LABEL_SIGMA**2)
        condition.append(model_input)
        target.append(logits.masked_fill(~window, -1e4).flatten().softmax(dim=0))
        windows.append(window.flatten())
    return torch.stack(condition), torch.stack(target), torch.stack(windows)


def train(model, frames, steps):
    rng = np.random.default_rng(42)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(1, steps + 1):
        inputs, target, windows = training_batch(frames, rng)
        logits = model(inputs).flatten(1).masked_fill(~windows, -1e4)
        loss = -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(json.dumps({"step": step, "training_loss": loss.item()}), flush=True)


@torch.inference_mode()
def posterior_for(model, base, prior):
    inputs, origin, window = crop_input(base, prior)
    logits = model(inputs[None])[0, 0].masked_fill(~window, -1e4)
    posterior = logits.flatten().softmax(dim=0).reshape(CROP, CROP)
    return posterior, origin


def predict(model, base, prior):
    posterior, origin = posterior_for(model, base, prior)
    return origin + (GRID * posterior).sum(dim=(1, 2)).numpy()


def score(layer, target, point, truth):
    return {"mask_iou": mask_iou(layer, target),
            "grip_error_pixels": float(np.linalg.norm(point - truth))}


def evaluation_frames(motions=MOTIONS, manual_marks=None):
    rng = np.random.default_rng(2142)
    layouts = ("four_marks", "six_marks_near_crossing")
    marked_frames = set(chain.from_iterable(LAYOUTS.values()))
    for motion in motions:
        root = Path(f"runs/mpfb-sword-{motion}-inbetweens-3")
        metadata = json.loads((root / "poses.json").read_text())
        time = metadata["frame_times"]
        renders = root / "renders"
        frames = [name for name in metadata["poses"][1:] if name not in marked_frames]
        neutral = renders / "neutral"
        reference = rgba(neutral / f"{TEST_STYLE}.png")
        source = landmarks(neutral, reference.size)
        guides = {name: landmarks(renders / name, reference.size) for name in frames + sorted(marked_frames)}
        offsets = {name: disk_noise(rng, 1.0) for name in sorted(marked_frames)}
        for layout in layouts:
            keys = sorted(LAYOUTS[layout], key=time.__getitem__)
            sample_times = np.array([time[key] for key in keys])
            samples = np.stack([
                guides[key]["grip"] + offsets[key] if manual_marks is None else manual_marks[motion][key]
                for key in keys
            ])
            for name in frames:
                folder = renders / name
                prior = interpolate_cubic(time[name], sample_times, samples)
                yield motion, layout, name, folder, reference, source, guides[name], prior


def evaluate(model):
    rows = []
    review = ROOT / "review"
    bundle = ROOT / "layer-review.zip"
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for motion, layout, name, folder, reference, source, truth, prior in evaluation_frames():
            base_path, target_path = folder / "base.png", folder / f"{TEST_STYLE}.png"
            base, target = rgba(base_path), alpha_mask(rgba(target_path))
            refined = predict(model, base, prior)
            grips = {"interpolation": prior, "heatmap": refined,
                     "half_heatmap": (prior + refined) / 2, "exact_grip": truth["grip"]}
            layers = {key: warp_profile(reference, source, truth, point) for key, point in grips.items()}
            scores = {key: score(layers[key], target, point, truth["grip"]) for key, point in grips.items()}
            rows.append({"motion": motion, "layout": layout, "frame": name, "scores": scores})
            export_layers(review / motion / layout / name, archive, base_path, target_path, base, {
                "interpolation.png": layers["interpolation"], "equipment.png": layers["heatmap"],
                "half-heatmap.png": layers["half_heatmap"], "exact-grip.png": layers["exact_grip"],
            }, review_root=review)
    with ZipFile(bundle) as archive:
        assert archive.testzip() is None
    return rows, ("four_marks", "six_marks_near_crossing")


def summary(rows):
    return {method: {
        metric: mean(row["scores"][method][metric] for row in rows)
        for metric in ("mask_iou", "grip_error_pixels")
    } for method in rows[0]["scores"]}


def starting_error_diagnostic(rows):
    results = {}
    for lower, upper in ((0, 1), (1, 3), (3, 9), (9, float("inf"))):
        subset = [row for row in rows
                  if lower <= row["scores"]["interpolation"]["grip_error_pixels"] < upper]
        results[f"{lower}-{upper}"] = {
            "frames": len(subset),
            "mean_iou": {method: mean(row["scores"][method]["mask_iou"] for row in subset)
                         for method in ("interpolation", "heatmap", "half_heatmap")} if subset else {},
        }
    return results


def preview():
    titles = ("Clean base", "Keyframe interpolation", "Grip heatmap", "Exact grip", "Blender target")
    canvas = Image.new("RGB", (192 * len(titles), 24 + 192 * len(MOTIONS)), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for column, title in enumerate(titles):
        draw.text((column * 192 + 8, 8), title, fill="#233444")
    for row, motion in enumerate(MOTIONS):
        folder = ROOT / "review" / motion / "six_marks_near_crossing" / "start-to-mid-2"
        base = rgba(folder / "base.png")
        paths = ("interpolation.png", "equipment.png", "exact-grip.png", "target.png")
        images = [base, *(Image.alpha_composite(base, rgba(folder / filename)) for filename in paths)]
        for col, image in enumerate(images):
            tile = image.resize((192, 192), Image.Resampling.NEAREST)
            canvas.paste(tile, (col * 192, 24 + row * 192), tile)
        draw.text((8, 28 + row * 192), motion, fill="#233444")
    canvas.save(ROOT / "preview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    ROOT.mkdir(exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    frames, profiles = training_data()
    model = model_instance()
    train(model, frames, args.steps)
    torch.save({"model": model.state_dict(), "crop_size": CROP, "width": WIDTH, "steps": args.steps},
               ROOT / "grip-heatmap.pt")
    rows, layouts = evaluate(model.eval())
    report = {
        "scope": "Train on clean bodies from three new procedural body profiles with randomized poses. Evaluate the original three synthetic swing motions and their body profiles using the crystal sword.",
        "model": "A local positional heatmap trained with a clean body crop and a coarse grip prior. Its mean location replaces the coarse grip. Blade guides remain exact.",
        "protocol": "Fixed 13 unmarked frames per motion and layout. Each simulated keyframe grip has an offset of at most one pixel, shared between layouts. Baseline and heatmap share the same starting interpolation.",
        "training_layers": len(frames),
        "training_body_profiles": profiles,
        "steps": args.steps,
        "overall": {layout: summary([row for row in rows if row["layout"] == layout]) for layout in layouts},
        "by_motion": {motion: {layout: summary([row for row in rows if row["layout"] == layout and row["motion"] == motion])
                                for layout in layouts} for motion in MOTIONS},
        "samples": rows,
        "diagnostic_bins_by_true_starting_grip_error_pixels": starting_error_diagnostic(rows),
    }
    preview()
    save_json(ROOT / "comparison.json", report)
    print(json.dumps(report["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()
