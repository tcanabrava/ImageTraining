"""Learn a single grip, angle, and projected-length correction for a sword."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

from equipment_fitter.data import rgba, save_json
from measure_mpfb_sword_visibility import landmarks, warp_profile
from train_mpfb_sword_refiner import (
    MOTIONS, SCENARIOS, TEST_STYLE, adjust_guides, export_layers, inputs_for,
    perturb_placement, score, summary, train_examples,
)

ROOT = Path("runs/mpfb-sword-transform")
METHODS = ("geometry", "full_correction", "half_correction", "grip_only")
CORRECTION_UNITS = np.array((2.5, 2.5, np.deg2rad(10.0), 0.13))


def build_model():
    model = nn.Sequential(
        nn.Conv2d(8, 12, 5, stride=2, padding=2), nn.SiLU(),
        nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.SiLU(),
        nn.Conv2d(20, 24, 3, stride=2, padding=1), nn.SiLU(),
        nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        nn.Linear(24 * 16, 48), nn.SiLU(), nn.Linear(48, 4), nn.Tanh(),
    )
    nn.init.zeros_(model[-2].weight)
    nn.init.zeros_(model[-2].bias)
    return model


def training_batch(examples, rng, batch_size):
    inputs, corrections = [], []
    for index in rng.integers(len(examples), size=batch_size):
        base, _, reference, source, guides = examples[index]
        limits = SCENARIOS["exact"] if rng.uniform() < 0.2 else (2.5, 10.0, 0.12)
        rough_guides, perturbation = perturb_placement(guides, rng, limits)
        rough = warp_profile(reference, source, rough_guides, rough_guides["grip"])
        item, _ = inputs_for(base, rough, rough_guides["grip"])
        inputs.append(item)
        corrections.append(-perturbation / CORRECTION_UNITS)
    return torch.stack(inputs), torch.tensor(np.stack(corrections), dtype=torch.float32)


def train(model, examples, rng, steps):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(1, steps + 1):
        inputs, target = training_batch(examples, rng, 8)
        prediction = model(inputs)
        loss = F.smooth_l1_loss(prediction, target)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(json.dumps({"step": step, "training_loss": loss.item()}), flush=True)


@torch.inference_mode()
def evaluate(model):
    rng = np.random.default_rng(814)
    rows = []
    review = ROOT / "review"
    bundle = ROOT / "layer-review.zip"
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for motion in MOTIONS:
            root = Path(f"runs/mpfb-sword-{motion}-inbetweens-3")
            metadata = json.loads((root / "poses.json").read_text())
            renders = root / "renders"
            neutral = renders / "neutral"
            reference = rgba(neutral / f"{TEST_STYLE}.png")
            source = landmarks(neutral, reference.size)
            for pose in metadata["poses"][1:]:
                folder = renders / pose
                base_path, target_path = folder / "base.png", folder / f"{TEST_STYLE}.png"
                base, target = rgba(base_path), rgba(target_path)
                truth = landmarks(folder, base.size)
                for scenario, limits in SCENARIOS.items():
                    rough_guides, _ = perturb_placement(truth, rng, limits)
                    grip = rough_guides["grip"]
                    rough = warp_profile(reference, source, rough_guides, grip)
                    inputs, _ = inputs_for(base, rough, grip)
                    delta = model(inputs[None])[0].numpy() * CORRECTION_UNITS
                    layers = {"geometry": rough}
                    corrections = {"full_correction": delta, "half_correction": 0.5 * delta,
                                   "grip_only": delta * np.array([1, 1, 0, 0])}
                    grip_offsets = {"geometry": np.zeros(2)}
                    for name, correction in corrections.items():
                        updated = adjust_guides(rough_guides, correction[:2], correction[2], np.exp(correction[3]))
                        layers[name] = warp_profile(reference, source, updated, updated["grip"])
                        grip_offsets[name] = correction[:2]
                    result = {"motion": motion, "pose": pose, "scenario": scenario}
                    for name, layer in layers.items():
                        result[name] = score(layer, target, truth["grip"])
                        estimated_grip = grip + grip_offsets[name]
                        result[name]["grip_error_pixels"] = float(np.linalg.norm(estimated_grip - truth["grip"]))
                    rows.append(result)
                    if scenario == "moderate":
                        export_layers(review / motion / pose, archive, base_path, target_path, base, {
                            "geometry.png": rough,
                            "equipment.png": layers["full_correction"],
                            "half-correction.png": layers["half_correction"],
                            "grip-only.png": layers["grip_only"],
                        }, review_root=review)
    with ZipFile(bundle) as archive:
        assert archive.testzip() is None
    return rows


def metrics(rows):
    results = summary(rows, METHODS)
    for method in METHODS:
        results[method]["grip_error_pixels"] = float(np.mean([row[method]["grip_error_pixels"] for row in rows]))
    return results


def preview():
    pose = "start-to-mid-2"
    titles = ("Clean base", "Geometry only", "Whole-sword correction", "Half correction", "Blender target")
    canvas = Image.new("RGB", (192 * len(titles), 24 + 192 * len(MOTIONS)), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(titles):
        draw.text((col * 192 + 8, 8), title, fill="#233444")
    for row, motion in enumerate(MOTIONS):
        folder = ROOT / "review" / motion / pose
        base = rgba(folder / "base.png")
        paths = ("geometry.png", "equipment.png", "half-correction.png", "target.png")
        images = [base, *(Image.alpha_composite(base, rgba(folder / path)) for path in paths)]
        for col, image in enumerate(images):
            tile = image.resize((192, 192), Image.Resampling.NEAREST)
            canvas.paste(tile, (col * 192, 24 + row * 192), tile)
        draw.text((8, 28 + row * 192), motion, fill="#233444")
    canvas.save(ROOT / "preview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    ROOT.mkdir(exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    examples = train_examples()
    model = build_model()
    train(model, examples, np.random.default_rng(42), args.steps)
    torch.save({"model": model.state_dict(), "steps": args.steps, "units": CORRECTION_UNITS.tolist()},
               ROOT / "transform.pt")
    rows = evaluate(model.eval())
    report = {
        "scope": "The original neutral body and two swords train the transform; the crystal sword, motions, and body profiles are held out. Input perturbations match the local refiner benchmark.",
        "model": "One bounded correction to grip position, screen-space angle, and projected length. Appearance comes from warping the neutral sprite once.",
        "training_layers": len(examples),
        "steps": args.steps,
        "test_perturbation_limits": SCENARIOS,
        "overall": {name: metrics([row for row in rows if row["scenario"] == name]) for name in SCENARIOS},
        "by_motion": {motion: {name: metrics([row for row in rows if row["motion"] == motion and row["scenario"] == name])
                                for name in SCENARIOS} for motion in MOTIONS},
        "samples": rows,
    }
    preview()
    save_json(ROOT / "comparison.json", report)
    print(json.dumps(report["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()
