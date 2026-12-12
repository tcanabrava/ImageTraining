"""Measure manual sword attachment marks on a new human body and swing."""
import json
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch

from equipment_fitter.data import rgba, save_json
from equipment_fitter.rgba_roundtrip import fidelity
from equipment_fitter.tensors import image_tensor
from measure_mpfb_sword_grip import blade_vector, silhouette_grip, summarize, target_at_grip
from measure_mpfb_sword_warp import composite, geometry_error, rotate_sprite

ROOT = Path("runs/mpfb-sword-swing")
MARKS = Path("configs/mpfb-sword-swing-marks.json")
OUTPUT = ROOT / "review"


def points(folder, size):
    raw = json.loads((folder / "landmarks.json").read_text())
    return {key: np.array(point) * size for key, point in raw.items()}


def preview(poses):
    labels = ("Clean base and grip mark", "Silhouette grip", "Manual grip and blade", "Exact rig guides", "Blender target")
    canvas = Image.new("RGB", (192 * len(labels), 27 + 192 * len(poses)), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for index, label in enumerate(labels):
        draw.text((index * 192 + 10, 7), label, fill="#233444")
    marks = json.loads(MARKS.read_text())
    for row, pose in enumerate(poses):
        folder = OUTPUT / pose
        base = rgba(folder / "base.png")
        marked = base.copy()
        x, y = marks[pose]["grip"]
        ImageDraw.Draw(marked).ellipse((x - 1.5, y - 1.5, x + 1.5, y + 1.5), fill="#e17120")
        images = [marked, *(Image.alpha_composite(base, rgba(folder / name))
                            for name in ("silhouette.png", "equipment.png", "rig.png", "target.png"))]
        for col, image in enumerate(images):
            tile = image.resize((192, 192), Image.Resampling.NEAREST)
            canvas.paste(tile, (col * 192, 24 + row * 192), tile)
        draw.text((10, 26 + row * 192), pose, fill="#233444")
    canvas.save(OUTPUT / "preview.png")


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    metadata = json.loads((ROOT / "poses.json").read_text())
    marks = json.loads(MARKS.read_text())
    poses = metadata["poses"][1:]
    if set(marks) != set(poses):
        raise ValueError("Manual marks must cover every non-neutral swing frame")
    renders = ROOT / "renders"
    neutral = renders / "neutral"
    reference_path = neutral / "sword-crystal.png"
    reference = rgba(reference_path)
    source = points(neutral, reference.size)
    silhouette_offset = source["grip"] - silhouette_grip(rgba(neutral / "base.png"), source["grip"])
    rows = []
    with ZipFile(OUTPUT / "layer-review.zip", "w", ZIP_DEFLATED) as archive:
        archive.write(MARKS, "manual-marks.json")
        for pose in poses:
            folder = renders / pose
            destination = OUTPUT / pose
            destination.mkdir(exist_ok=True)
            base_path, target_path = folder / "base.png", folder / "sword-crystal.png"
            base, target = rgba(base_path), rgba(target_path)
            truth = points(folder, base.size)
            grip = np.array(marks[pose]["grip"])
            vector = np.array(marks[pose]["blade_vector"])
            exact_grip = truth["grip"]
            exact_vector = blade_vector(truth)
            silhouette = silhouette_grip(base, source["grip"]) + silhouette_offset
            methods = {
                "exact_grip_and_blade": (exact_grip, exact_vector, "rig.png"),
                "manual_grip_exact_blade": (grip, exact_vector, "manual-grip.png"),
                "exact_grip_manual_blade": (exact_grip, vector, "manual-blade.png"),
                "manual_grip_and_blade": (grip, vector, "equipment.png"),
                "silhouette_grip_manual_blade": (silhouette, vector, "silhouette.png"),
            }
            comparisons = {}
            for method, (point, axis, name) in methods.items():
                layer = rotate_sprite(reference, source, target_at_grip(point, axis), scale_length=True)
                layer.save(destination / name)
                scores = fidelity([image_tensor(layer)], [image_tensor(target)])
                comparisons[method] = {
                    "alpha_iou": scores["alpha_iou"],
                    "soft_target_foreground_composite_mae": scores["soft_target_foreground_composite_mae"],
                    "grip_error_pixels": float(np.linalg.norm(point - exact_grip)),
                    "visible_geometry": geometry_error(layer, target, exact_grip),
                }
            for path, name in ((base_path, "base.png"), (target_path, "target.png"),
                               (reference_path, "reference.png")):
                (destination / name).write_bytes(path.read_bytes())
            composite(base, rgba(destination / "equipment.png"), destination / "composite.png")
            for path in sorted(destination.glob("*.png")):
                archive.write(path, path.relative_to(OUTPUT))
            rows.append({"pose": pose, "methods": comparisons})
    with ZipFile(OUTPUT / "layer-review.zip") as archive:
        assert archive.testzip() is None
    report = {
        "scope": "Six sword swing frames on a new MPFB body in one camera view; the crystal sword design is shared with the prior benchmark.",
        "annotation": "Grip marks were read from enlarged clean base frames before viewing rendered targets or projected coordinates. Blade guides were marked from the visible centerline of the rendered reference swing and represent supplied pose directions and lengths.",
        "mean": summarize(rows, rows[0]["methods"]),
        "samples": rows,
    }
    preview(poses[:1] + poses[2:4] + poses[-1:])
    save_json(OUTPUT / "comparison.json", report)
    print(json.dumps(report["mean"], indent=2))


if __name__ == "__main__":
    main()
