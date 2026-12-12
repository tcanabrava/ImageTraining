"""Measure sword placement from the projected grip and blade axis."""
import json
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageChops, ImageDraw
import torch

from equipment_fitter.data import rgba, save_json
from equipment_fitter.rgba_roundtrip import fidelity
from equipment_fitter.tensors import image_tensor

ROOT = Path("runs/mpfb-props-pilot")
OUTPUT = ROOT / "sword-warp"
METHODS = ("copy", "translate", "rotate", "rotate_and_scale", "learned")


def sword_points(folder, style, size):
    markers = json.loads((folder / "sword-landmarks.json").read_text())[style]
    return {name: np.array(point) * size for name, point in markers.items()}


def rotate_sprite(reference, source, target, *, scale_length):
    source_vector = source["tip"] - source["guard"]
    target_vector = target["tip"] - target["guard"]
    source_length = np.linalg.norm(source_vector)
    target_length = np.linalg.norm(target_vector)
    if min(source_length, target_length) < 1:
        raise ValueError("The blade projection is shorter than one pixel")
    source_axis = source_vector / source_length
    target_axis = target_vector / target_length
    source_normal = np.array((-source_axis[1], source_axis[0]))
    target_normal = np.array((-target_axis[1], target_axis[0]))
    length_ratio = target_length / source_length if scale_length else 1.0
    inverse = np.outer(source_axis, target_axis) / length_ratio + np.outer(source_normal, target_normal)
    translation = source["grip"] - inverse @ target["grip"]
    coefficients = np.column_stack((inverse, translation)).ravel().tolist()
    return reference.transform(reference.size, Image.Transform.AFFINE, coefficients, Image.Resampling.BICUBIC)


def visible_geometry(image, grip):
    y, x = np.where(np.asarray(image.getchannel("A")) >= 128)
    if not len(x):
        return None
    vectors = np.column_stack((x, y)) + 0.5 - grip
    lengths = np.linalg.norm(vectors, axis=1)
    # The blade is longer than the handle. Average a few end pixels to reduce quantization.
    end = vectors[lengths >= lengths.max() - 0.75].mean(axis=0)
    return float(lengths.min()), end


def geometry_error(image, target, grip):
    predicted, actual = visible_geometry(image, grip), visible_geometry(target, grip)
    if predicted is None or actual is None:
        return None
    grip_distance, tip = predicted
    _, target_tip = actual
    length, target_length = np.linalg.norm(tip), np.linalg.norm(target_tip)
    cosine = np.dot(tip, target_tip) / max(length * target_length, 1e-8)
    return {
        "grip_to_nearest_visible_pixel": grip_distance,
        "blade_direction_error_degrees": float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
        "blade_reach_error_pixels": float(abs(length - target_length)),
    }


def composite(base, layer, path):
    result = Image.alpha_composite(base, layer)
    result.save(path)
    assert ImageChops.difference(result, rgba(path)).getbbox(alpha_only=False) is None


def preview(metadata, style, report):
    poses = list(metadata["poses"]["holdout"])
    pose = max(poses, key=lambda pose: next(
        row["errors"]["translate"]["blade_direction_error_degrees"]
        for row in report if row["pose"] == pose and row["view"] == "three-quarter"
    ))
    folder = OUTPUT / style / pose / "three-quarter"
    labels = ("Original base", "Slide", "Slide and rotate", "Also match length", "Blender target")
    base = rgba(folder / "base.png")
    images = [base, *(Image.alpha_composite(base, rgba(folder / filename)) for filename in (
        "translate.png", "rotate.png", "equipment.png", "target.png"
    ))]
    canvas = Image.new("RGB", (192 * len(images), 218), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for i, (label, image) in enumerate(zip(labels, images)):
        draw.text((i * 192 + 12, 9), label, fill="#233444")
        tile = image.resize((192, 192), Image.Resampling.NEAREST)
        canvas.paste(tile, (i * 192, 25), tile)
    canvas.save(OUTPUT / "preview.png")


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    metadata = json.loads((ROOT / "poses.json").read_text())
    renders = ROOT / "renders/neutral"
    styles = {name: spec["split"] for name, spec in metadata["styles"].items() if spec["category"] == "sword"}
    fitted = ROOT / "fitted/evaluation/review/neutral"
    report = {
        "scope": "Six held-out poses and two views per sword on one MPFB body. Warp inputs use exact grip and blade-axis projections from the rig and modeled prop. The destination equipment image is used only for scoring.",
        "geometry_metric": "Angles and distances compare farthest visible pixels from the projected grip across nonempty alpha masks (threshold 0.5). The grip distance checks adjacency and includes fingers obscuring the handle.",
        "styles": {},
    }
    bundle_path = OUTPUT / "layer-review.zip"
    with ZipFile(bundle_path, "w", ZIP_DEFLATED) as archive:
        for style, split in styles.items():
            samples, scores = [], {}
            for view in metadata["views"]:
                reference_dir = renders / "reference/neutral" / view
                reference_path = reference_dir / f"{style}.png"
                reference = rgba(reference_path)
                source = sword_points(reference_dir, style, reference.size)
                all_pred = {method: [] for method in METHODS}
                all_targets = []
                for pose in metadata["poses"]["holdout"]:
                    folder = renders / "holdout" / pose / view
                    dst = OUTPUT / style / pose / view
                    dst.mkdir(parents=True, exist_ok=True)
                    base_path = folder / "base.png"
                    target_path = folder / f"{style}.png"
                    base, target = rgba(base_path), rgba(target_path)
                    target_coordinates = sword_points(folder, style, target.size)
                    offset = tuple(round(float(value)) for value in target_coordinates["grip"] - source["grip"])
                    translated = Image.new("RGBA", reference.size)
                    translated.paste(reference, offset)
                    prediction = {
                        "copy": reference,
                        "translate": translated,
                        "rotate": rotate_sprite(reference, source, target_coordinates, scale_length=False),
                        "rotate_and_scale": rotate_sprite(reference, source, target_coordinates, scale_length=True),
                        "learned": rgba(fitted / pose / view / style / "equipment.png"),
                    }
                    all_targets.append(image_tensor(target))
                    for method, layer in prediction.items():
                        all_pred[method].append(image_tensor(layer))
                    samples.append({
                        "pose": pose, "view": view,
                        "errors": {method: geometry_error(layer, target, target_coordinates["grip"])
                                   for method, layer in prediction.items()},
                    })
                    for source_path, name in ((base_path, "base.png"), (target_path, "target.png"),
                                              (reference_path, "reference.png")):
                        (dst / name).write_bytes(source_path.read_bytes())
                    for method, name in (("translate", "translate.png"), ("rotate", "rotate.png"),
                                         ("rotate_and_scale", "equipment.png"), ("learned", "learned.png")):
                        prediction[method].save(dst / name)
                    composite(base, prediction["rotate_and_scale"], dst / "composite.png")
                    for path in sorted(dst.glob("*.png")):
                        archive.write(path, path.relative_to(OUTPUT))
                scores[view] = {method: fidelity(layers, all_targets) for method, layers in all_pred.items()}
            summary = {}
            for method in METHODS:
                errors = [sample["errors"][method] for sample in samples if sample["errors"][method] is not None]
                summary[method] = {
                    "alpha_iou": mean(view[method]["alpha_iou"] for view in scores.values()),
                    "foreground_error": mean(view[method]["soft_target_foreground_composite_mae"] for view in scores.values()),
                    "visible_frames": len(errors),
                    **({metric: mean(row[metric] for row in errors) for metric in errors[0]} if errors else {}),
                }
            report["styles"][style] = {"design_split": split, "mean": summary, "by_view": scores, "samples": samples}
    with ZipFile(bundle_path) as archive:
        assert archive.testzip() is None
    preview(metadata, "sword-crystal", report["styles"]["sword-crystal"]["samples"])
    save_json(OUTPUT / "comparison.json", report)
    print(json.dumps(report["styles"]["sword-crystal"]["mean"], indent=2))


if __name__ == "__main__":
    main()
