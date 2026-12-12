"""Estimate sword grips from base images and compare them with rig projections."""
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
from measure_mpfb_sword_warp import ROOT, composite, geometry_error, rotate_sprite, sword_points

OUTPUT = ROOT / "estimated-sword-grip"
STYLE = "sword-crystal"
TRAIN_STYLE = "sword-straight"


def silhouette_grip(base, reference_grip):
    alpha = np.asarray(base.getchannel("A"))
    y, x = np.where(alpha >= 128)
    half_band = 0.18 * (y.max() - y.min() + 1)
    is_arm_height = np.abs(y + 0.5 - reference_grip[1]) <= half_band
    arm_x, arm_y = x[is_arm_height], y[is_arm_height]
    if not len(arm_x):
        return reference_grip.copy()
    edge = arm_x <= arm_x.min() + 2
    return np.array([np.median(arm_x[edge]) + 0.5, np.median(arm_y[edge]) + 0.5])


def features(path):
    alpha = rgba(path).getchannel("A").resize((24, 24), Image.Resampling.BOX)
    return np.asarray(alpha, dtype=np.float64).ravel() / 255


def blade_vector(points):
    return points["tip"] - points["guard"]


def fit_view(renders, metadata, view, size):
    reference = renders / "reference/neutral" / view
    train_reference_length = np.linalg.norm(blade_vector(sword_points(reference, TRAIN_STYLE, size)))
    directories = [renders / "train" / pose / view for pose in metadata["poses"]["train"]]
    inputs = np.stack([features(folder / "base.png") for folder in directories])
    markers = [sword_points(folder, TRAIN_STYLE, size) for folder in directories]
    targets = np.stack([np.concatenate((p["grip"], blade_vector(p) / train_reference_length)) for p in markers])
    center = inputs.mean(axis=0)
    target_center = targets.mean(axis=0)
    centered = inputs - center
    gram = centered @ centered.T
    penalty = 0.1 * np.trace(gram) / len(gram)
    weights = centered.T @ np.linalg.solve(gram + penalty * np.eye(len(gram)), targets - target_center)
    return center, target_center, weights


def target_at_grip(grip, vector):
    return {"grip": grip, "guard": grip, "tip": grip + vector}


def summarize(rows, methods):
    results = {}
    for method in methods:
        scores = [row["methods"][method] for row in rows]
        errors = [value["visible_geometry"] for value in scores if value["visible_geometry"] is not None]
        results[method] = {
            "mean_mask_iou": mean(value["alpha_iou"] for value in scores),
            "mean_foreground_error": mean(value["soft_target_foreground_composite_mae"] for value in scores),
            "mean_grip_error_pixels": mean(value["grip_error_pixels"] for value in scores),
            "frames_with_visible_geometry": len(errors),
        }
        if errors:
            results[method].update({
                "mean_visible_blade_angle_error_degrees": mean(value["blade_direction_error_degrees"] for value in errors),
                "mean_visible_blade_reach_error_pixels": mean(value["blade_reach_error_pixels"] for value in errors),
            })
    return results


def preview():
    titles = ("Base frame", "Marked grip, given angle", "Silhouette grip, given angle",
              "Image-only estimate", "Blender target")
    comparisons = (("holdout-01", "three-quarter"), ("reach", "front"))
    canvas = Image.new("RGB", (192 * len(titles), 424), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for index, title in enumerate(titles):
        draw.text((index * 192 + 10, 9), title, fill="#233444")
    for row, (pose, view) in enumerate(comparisons):
        directory = OUTPUT / pose / view
        base = rgba(directory / "base.png")
        paths = ("marked-grip.png", "equipment.png", "image-only.png", "target.png")
        images = [base, *(Image.alpha_composite(base, rgba(directory / name)) for name in paths)]
        for col, image in enumerate(images):
            tile = image.resize((192, 192), Image.Resampling.NEAREST)
            canvas.paste(tile, (col * 192, 28 + row * 196), tile)
    canvas.save(OUTPUT / "preview.png")


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    metadata = json.loads((ROOT / "poses.json").read_text())
    renders = ROOT / "renders/neutral"
    rows = []
    bundle_path = OUTPUT / "layer-review.zip"
    with ZipFile(bundle_path, "w", ZIP_DEFLATED) as archive:
        for view in metadata["views"]:
            neutral = renders / "reference/neutral" / view
            reference_path = neutral / f"{STYLE}.png"
            reference = rgba(reference_path)
            source = sword_points(neutral, STYLE, reference.size)
            reference_length = np.linalg.norm(blade_vector(source))
            # The neutral reference and its attachment marks are available when importing the sprite.
            neutral_edge = silhouette_grip(rgba(neutral / "base.png"), source["grip"])
            center, target_center, weights = fit_view(renders, metadata, view, reference.size)
            for pose in metadata["poses"]["holdout"]:
                folder = renders / "holdout" / pose / view
                base_path, target_path = folder / "base.png", folder / f"{STYLE}.png"
                base, target = rgba(base_path), rgba(target_path)
                truth = sword_points(folder, STYLE, base.size)
                exact_grip = truth["grip"]
                exact_vector = blade_vector(truth)
                estimated = (features(base_path) - center) @ weights + target_center
                predicted_grip = estimated[:2]
                silhouette = silhouette_grip(base, source["grip"]) - neutral_edge + source["grip"]
                given_angle = exact_vector / np.linalg.norm(exact_vector) * reference_length
                variants = {
                    "exact_grip_and_blade": (exact_grip, exact_vector, "rig.png"),
                    "marked_grip_given_angle": (exact_grip, given_angle, "marked-grip.png"),
                    "silhouette_grip_exact_blade": (silhouette, exact_vector, "silhouette.png"),
                    "silhouette_grip_given_angle": (silhouette, given_angle, "equipment.png"),
                    "estimated_grip_exact_blade": (predicted_grip, exact_vector, "estimated-grip.png"),
                    "estimated_grip_given_angle": (predicted_grip, given_angle, "estimated-grip-given-angle.png"),
                    "estimated_grip_and_blade": (predicted_grip, estimated[2:] * reference_length, "image-only.png"),
                }
                destination = OUTPUT / pose / view
                destination.mkdir(parents=True, exist_ok=True)
                comparisons = {}
                for method, (grip, vector, name) in variants.items():
                    layer = rotate_sprite(reference, source, target_at_grip(grip, vector), scale_length=True)
                    layer.save(destination / name)
                    scores = fidelity([image_tensor(layer)], [image_tensor(target)])
                    comparisons[method] = {
                        "alpha_iou": scores["alpha_iou"],
                        "soft_target_foreground_composite_mae": scores["soft_target_foreground_composite_mae"],
                        "grip_error_pixels": float(np.linalg.norm(grip - exact_grip)),
                        "visible_geometry": geometry_error(layer, target, exact_grip),
                    }
                for path, name in ((base_path, "base.png"), (target_path, "target.png"),
                                   (reference_path, "reference.png")):
                    (destination / name).write_bytes(path.read_bytes())
                composite(base, rgba(destination / "equipment.png"), destination / "composite.png")
                for path in sorted(destination.glob("*.png")):
                    archive.write(path, path.relative_to(OUTPUT))
                rows.append({"pose": pose, "view": view, "methods": comparisons})
    with ZipFile(bundle_path) as archive:
        assert archive.testzip() is None
    report = {
        "scope": "One held-out sword style on six held-out poses in two known camera views of one body. Per-frame mask IoU is averaged equally. Reference marks come from Blender and stand in for import-time annotations.",
        "training": "One ridge regression per camera on 18 training-pose base alpha masks, with grip and normalized blade vectors from the straight sword. The held-out sword and poses are omitted from fitting.",
        "mean": summarize(rows, rows[0]["methods"]),
        "by_view": {view: summarize([row for row in rows if row["view"] == view], rows[0]["methods"])
                    for view in metadata["views"]},
        "samples": rows,
    }
    preview()
    save_json(OUTPUT / "comparison.json", report)
    print(json.dumps(report["mean"], indent=2))


if __name__ == "__main__":
    main()
