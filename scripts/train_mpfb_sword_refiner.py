"""Train a local, color-preserving refiner for an already placed sword layer."""
import argparse
import json
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageChops, ImageDraw
import torch
from torch.nn import functional as F

from equipment_fitter.data import rgba, save_json
from equipment_fitter.model import EquipmentUNet
from equipment_fitter.rgba_roundtrip import fidelity
from equipment_fitter.tensors import image_tensor
from measure_mpfb_sword_visibility import landmarks, warp_profile
from measure_mpfb_sword_warp import ROOT as PROP_ROOT, geometry_error, sword_points

ROOT = Path("runs/mpfb-sword-refiner")
TRAIN_STYLES = ("sword-straight", "sword-short")
TEST_STYLE = "sword-crystal"
SCENARIOS = {"exact": (0.0, 0.0, 0.0), "mild": (1.0, 4.0, 0.05), "moderate": (2.0, 8.0, 0.10)}
MOTIONS = ("swing", "backhand", "overhead")
METHODS = ("geometry", "refined", "displacement_only", "visibility_only")
CROP = 56
MODEL_WIDTH = 8


def adjust_guides(guides, grip_offset, angle, scale):
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array(((cosine, -sine), (sine, cosine)))
    guard = guides["guard"]
    return {
        "grip": guides["grip"] + grip_offset,
        "guard": guard,
        "tip": guard + rotation @ (guides["tip"] - guard) * scale,
        "blade_edge": guard + rotation @ (guides["blade_edge"] - guard),
        "blade_face": guard + rotation @ (guides["blade_face"] - guard),
    }


def perturb_placement(guides, rng, limits):
    max_shift, max_angle, max_scale = limits
    radius = max_shift * np.sqrt(rng.uniform())
    phi = rng.uniform(0, 2 * np.pi)
    grip_offset = radius * np.array([np.cos(phi), np.sin(phi)])
    angle = np.deg2rad(rng.uniform(-max_angle, max_angle))
    scale = 1 + rng.uniform(-max_scale, max_scale)
    return adjust_guides(guides, grip_offset, angle, scale), np.array([*grip_offset, angle, np.log(scale)])


def rough_placement(reference, source, guides, rng, limits):
    adjusted, _ = perturb_placement(guides, rng, limits)
    return warp_profile(reference, source, adjusted, adjusted["grip"]), adjusted["grip"]


def crop_bounds(grip):
    x, y = (int(round(value)) - CROP // 2 for value in grip)
    return x, y, x + CROP, y + CROP


def premultiply(tensor):
    return torch.cat((tensor[..., :3, :, :] * tensor[..., 3:4, :, :], tensor[..., 3:4, :, :]), dim=-3)


def inputs_for(base, rough, grip):
    bounds = crop_bounds(grip)
    body = premultiply(image_tensor(base.crop(bounds)))
    layer = premultiply(image_tensor(rough.crop(bounds)))
    return torch.cat((body, layer)), bounds


def make_model():
    model = EquipmentUNet(MODEL_WIDTH, output_channels=3, input_channels=8)
    torch.nn.init.zeros_(model.output.weight)
    with torch.no_grad():
        model.output.bias.copy_(torch.tensor([0.0, 0.0, 4.5]))
    return model


def refine(model, inputs, *, displacement=True, visibility=True):
    corrections = model(inputs)
    height, width = inputs.shape[-2:]
    y, x = torch.meshgrid(torch.linspace(-1, 1, height, device=inputs.device),
                          torch.linspace(-1, 1, width, device=inputs.device), indexing="ij")
    grid = torch.stack((x, y), dim=-1)[None]
    # Restrict the residual warp to three pixels in either direction.
    step = inputs.new_tensor((6 / (width - 1), 6 / (height - 1)))
    offset = corrections[:, :2].tanh().permute(0, 2, 3, 1) * step
    layer = inputs[:, 4:8]
    if displacement:
        layer = F.grid_sample(layer, grid + offset, align_corners=True)
    if visibility:
        layer = layer * corrections[:, 2:3].sigmoid()
    return layer, offset


def loss_for(prediction, target, offset):
    alpha = prediction[:, 3:4]
    expected = target[:, 3:4]
    dims = (1, 2, 3)
    mass = expected.sum(dims).clamp_min(1)
    alpha_error = (alpha - expected).abs().sum(dims) / mass
    dice = 1 - (2 * (alpha * expected).sum(dims) + 1) / (alpha.sum(dims) + mass + 1)
    color_error = (prediction[:, :3] - target[:, :3]).abs().sum(dims) / (3 * mass)
    return (alpha_error + dice + 0.7 * color_error).mean() + 0.05 * offset.abs().mean()


def train_examples():
    metadata = json.loads((PROP_ROOT / "poses.json").read_text())
    renders = PROP_ROOT / "renders/neutral"
    examples = []
    for view in metadata["views"]:
        neutral = renders / "reference/neutral" / view
        for style in TRAIN_STYLES:
            reference = rgba(neutral / f"{style}.png")
            source = sword_points(neutral, style, reference.size)
            for pose in metadata["poses"]["train"]:
                folder = renders / "train" / pose / view
                base = rgba(folder / "base.png")
                target = rgba(folder / f"{style}.png")
                guides = sword_points(folder, style, base.size)
                examples.append((base, target, reference, source, guides))
    return examples


def training_batch(examples, rng, count):
    inputs, targets = [], []
    for index in rng.integers(len(examples), size=count):
        base, target, reference, source, guides = examples[index]
        # Include already well-positioned sprites alongside noisier edits.
        limits = SCENARIOS["exact"] if rng.uniform() < 0.2 else (2.5, 10.0, 0.12)
        rough, grip = rough_placement(reference, source, guides, rng, limits)
        conditioning, bounds = inputs_for(base, rough, grip)
        inputs.append(conditioning)
        targets.append(premultiply(image_tensor(target.crop(bounds))))
    return torch.stack(inputs), torch.stack(targets)


def train(model, steps, examples, rng):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(1, steps + 1):
        inputs, target = training_batch(examples, rng, 8)
        prediction, offset = refine(model, inputs)
        loss = loss_for(prediction, target, offset)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(json.dumps({"step": step, "training_loss": loss.item()}), flush=True)


@torch.inference_mode()
def refine_layer(model, base, rough, grip, *, displacement=True, visibility=True):
    inputs, bounds = inputs_for(base, rough, grip)
    prediction, _ = refine(model, inputs[None], displacement=displacement, visibility=visibility)
    color, alpha = prediction[0, :3], prediction[0, 3:4]
    rgba_tensor = torch.cat((color / alpha.clamp_min(1e-6), alpha))
    pixels = (rgba_tensor.permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    pixels[pixels[..., 3] == 0, :3] = 0
    layer = rough.copy()
    layer.paste(Image.fromarray(pixels), bounds[:2])
    return layer


def score(layer, target, grip):
    metrics = fidelity([image_tensor(layer)], [image_tensor(target)])
    geometry = geometry_error(layer, target, grip)
    return {"mask_iou": metrics["alpha_iou"],
            "foreground_error": metrics["soft_target_foreground_composite_mae"],
            "visible_geometry": geometry}


def export_layers(folder, archive, base_path, target_path, base, layers, *, review_root=ROOT / "review"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "base.png").write_bytes(base_path.read_bytes())
    (folder / "target.png").write_bytes(target_path.read_bytes())
    for name, layer in layers.items():
        layer.save(folder / name)
    composite = Image.alpha_composite(base, layers["equipment.png"])
    composite.save(folder / "composite.png")
    reloaded = Image.alpha_composite(rgba(folder / "base.png"), rgba(folder / "equipment.png"))
    assert ImageChops.difference(reloaded, rgba(folder / "composite.png")).getbbox(alpha_only=False) is None
    for path in sorted(folder.glob("*.png")):
        archive.write(path, path.relative_to(review_root))


def evaluate(model):
    rng = np.random.default_rng(814)
    rows = []
    review_zip = ROOT / "layer-review.zip"
    with ZipFile(review_zip, "w", ZIP_DEFLATED) as archive:
        for motion in MOTIONS:
            render_root = Path(f"runs/mpfb-sword-{motion}-inbetweens-3")
            metadata = json.loads((render_root / "poses.json").read_text())
            renders = render_root / "renders"
            neutral = renders / "neutral"
            reference = rgba(neutral / f"{TEST_STYLE}.png")
            source = landmarks(neutral, reference.size)
            for pose in metadata["poses"][1:]:
                folder = renders / pose
                base_path, target_path = folder / "base.png", folder / f"{TEST_STYLE}.png"
                base, target = rgba(base_path), rgba(target_path)
                truth = landmarks(folder, base.size)
                for scenario, limits in SCENARIOS.items():
                    rough, grip = rough_placement(reference, source, truth, rng, limits)
                    prediction = refine_layer(model, base, rough, grip)
                    rows.append({
                        "motion": motion, "pose": pose, "scenario": scenario,
                        "geometry": score(rough, target, truth["grip"]),
                        "refined": score(prediction, target, truth["grip"]),
                        "displacement_only": score(refine_layer(model, base, rough, grip, visibility=False),
                                                   target, truth["grip"]),
                        "visibility_only": score(refine_layer(model, base, rough, grip, displacement=False),
                                                 target, truth["grip"]),
                    })
                    if scenario == "moderate":
                        output = ROOT / "review" / motion / pose
                        export_layers(output, archive, base_path, target_path, base,
                                      {"geometry.png": rough, "equipment.png": prediction})
    with ZipFile(review_zip) as archive:
        assert archive.testzip() is None
    return rows


def summary(rows, methods=METHODS):
    results = {}
    for method in methods:
        scores = [row[method] for row in rows]
        visible = [score["visible_geometry"] for score in scores if score["visible_geometry"] is not None]
        results[method] = {
            "frames": len(scores),
            "mask_iou": mean(score["mask_iou"] for score in scores),
            "foreground_error": mean(score["foreground_error"] for score in scores),
            "frames_with_visible_geometry": len(visible),
            "blade_angle_error_degrees": mean(row["blade_direction_error_degrees"] for row in visible) if visible else None,
            "blade_reach_error_pixels": mean(row["blade_reach_error_pixels"] for row in visible) if visible else None,
            "grip_to_nearest_visible_pixel": mean(row["grip_to_nearest_visible_pixel"] for row in visible) if visible else None,
        }
    return results


def preview():
    poses = ("start", "start-to-mid-2", "follow")
    titles = ("Clean base", "Geometry only", "Learned refinement", "Blender target")
    canvas = Image.new("RGB", (192 * len(titles), 24 + 192 * len(poses)), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(titles):
        draw.text((col * 192 + 8, 8), title, fill="#233444")
    for row, pose in enumerate(poses):
        folder = ROOT / "review" / "swing" / pose
        base = rgba(folder / "base.png")
        images = [base, *(Image.alpha_composite(base, rgba(folder / filename)) for filename in
                          ("geometry.png", "equipment.png", "target.png"))]
        for col, image in enumerate(images):
            tile = image.resize((192, 192), Image.Resampling.NEAREST)
            canvas.paste(tile, (col * 192, 24 + row * 192), tile)
        draw.text((8, 28 + row * 192), pose, fill="#233444")
    canvas.save(ROOT / "preview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a previously trained refiner.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = make_model()
    examples = train_examples()
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if state["crop_size"] != CROP or state["width"] != MODEL_WIDTH:
            raise ValueError("Incompatible refiner checkpoint")
        model.load_state_dict(state["model"])
        steps = state.get("steps")
    else:
        steps = args.steps
        train(model, steps, examples, np.random.default_rng(42))
        torch.save({"model": model.state_dict(), "crop_size": CROP, "width": MODEL_WIDTH, "steps": steps},
                   ROOT / "refiner.pt")
    rows = evaluate(model.eval())
    report = {
        "scope": "Train on the original MPFB prop pilot's neutral body, two known sword designs, and 18 static poses in two views. Evaluate the held-out crystal sword on three different motions, with body profiles and camera views absent from training.",
        "model": "Local residual warp plus visibility. RGB is sampled from the rough sword layer.",
        "steps": steps,
        "training_layers": len(examples),
        "test_perturbation_limits": SCENARIOS,
        "perturbation_units": "Maximum radial grip displacement in pixels, absolute angle in degrees, and fraction of blade length.",
        "overall": {name: summary([row for row in rows if row["scenario"] == name]) for name in SCENARIOS},
        "by_motion": {motion: {name: summary([row for row in rows if row["motion"] == motion and row["scenario"] == name])
                                for name in SCENARIOS} for motion in MOTIONS},
        "samples": rows,
    }
    preview()
    save_json(ROOT / "comparison.json", report)
    print(json.dumps(report["overall"], indent=2), flush=True)


if __name__ == "__main__":
    main()
