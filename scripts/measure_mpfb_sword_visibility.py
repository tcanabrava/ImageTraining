"""Measure width-aware sword warping and approximate body occlusion."""
import json
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch

from equipment_fitter.data import rgba, save_json
from equipment_fitter.rgba_roundtrip import fidelity
from equipment_fitter.tensors import image_tensor
from measure_mpfb_sword_grip import blade_vector, summarize
from measure_mpfb_sword_swing import MARKS, ROOT
from measure_mpfb_sword_warp import ROOT as PROP_ROOT
from measure_mpfb_sword_warp import composite, geometry_error, rotate_sprite, sword_points

OUTPUT = ROOT / "width-and-visibility"


def landmarks(directory, size):
    raw = json.loads((directory / "width-landmarks.json").read_text())
    return {name: np.array(point) * size for name, point in raw.items()}


def projected_basis(points):
    return np.column_stack((blade_vector(points), points["blade_edge"] - points["guard"]))


def warp_width(reference, source, target, grip):
    inverse = projected_basis(source) @ np.linalg.inv(projected_basis(target))
    offset = source["grip"] - inverse @ grip
    values = np.column_stack((inverse, offset)).ravel().tolist()
    return reference.transform(reference.size, Image.Transform.AFFINE, values, Image.Resampling.BICUBIC)


def blade_profile(points):
    vector = blade_vector(points)
    length = np.linalg.norm(vector)
    axis = vector / length
    cross = np.array((-axis[1], axis[0]))
    # A thin blade still has a visible edge when its face turns away from the camera.
    half_width = sum(abs(np.dot(points[key] - points["guard"], cross))
                     for key in ("blade_edge", "blade_face"))
    return np.column_stack((vector, half_width * cross))


def warp_profile(reference, source, target, grip):
    inverse = blade_profile(source) @ np.linalg.inv(blade_profile(target))
    offset = source["grip"] - inverse @ grip
    values = np.column_stack((inverse, offset)).ravel().tolist()
    return reference.transform(reference.size, Image.Transform.AFFINE, values, Image.Resampling.BICUBIC)


def apply_visibility(layer, visibility):
    prediction = layer.copy()
    alpha = np.asarray(layer.getchannel("A"))
    prediction.putalpha(Image.fromarray(np.rint(alpha * visibility).astype(np.uint8)))
    return prediction


def check_earlier_poses():
    metadata = json.loads((PROP_ROOT / "poses.json").read_text())
    renders = PROP_ROOT / "renders/neutral"
    style = "sword-crystal"
    views = {}
    for view in metadata["views"]:
        neutral = renders / "reference/neutral" / view
        reference = rgba(neutral / f"{style}.png")
        source = sword_points(neutral, style, reference.size)
        rows = []
        for pose in metadata["poses"]["holdout"]:
            folder = renders / "holdout" / pose / view
            target = rgba(folder / f"{style}.png")
            points = sword_points(folder, style, target.size)
            control = rotate_sprite(reference, source, points, scale_length=True)
            profile = warp_profile(reference, source, points, points["grip"])
            target_tensor = image_tensor(target)
            rows.append([fidelity([image_tensor(layer)], [target_tensor])["alpha_iou"] for layer in (control, profile)])
        length, thickness = zip(*rows)
        views[view] = {"frames": len(rows), "length_only": mean(length), "thickness_aware": mean(thickness)}
    return {
        "scope": "Crystal sword, six earlier poses at each original camera. Same visible reference for both variants; no body depth mask.",
        "by_view": views,
        "mean": {key: mean(row[key] for row in views.values()) for key in ("length_only", "thickness_aware")},
    }


def make_preview(poses, chosen, label):
    labels = ("Clean base", "Length and rotation", "Planar width", label, "Blender target")
    canvas = Image.new("RGB", (192 * len(labels), 24 + 192 * len(poses)), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(labels):
        draw.text((col * 192 + 9, 8), label, fill="#233444")
    for row, pose in enumerate(poses):
        folder = OUTPUT / pose
        base = rgba(folder / "base.png")
        paths = ("rig-length.png", "rig-width.png", chosen, "target.png")
        images = [base, *(Image.alpha_composite(base, rgba(folder / name)) for name in paths)]
        for col, image in enumerate(images):
            tile = image.resize((192, 192), Image.Resampling.NEAREST)
            canvas.paste(tile, (col * 192, 24 + row * 192), tile)
        draw.text((8, 29 + row * 192), pose, fill="#233444")
    canvas.save(OUTPUT / "preview.png")


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    metadata = json.loads((ROOT / "poses.json").read_text())
    marks = json.loads(MARKS.read_text())
    poses = metadata["poses"][1:]
    rendered = ROOT / "renders"
    neutral = rendered / "neutral"
    source_path = neutral / "sword-crystal.png"
    unoccluded_path = neutral / "unoccluded-reference.png"
    visible_reference = rgba(source_path)
    unoccluded_reference = rgba(unoccluded_path)
    source = landmarks(neutral, visible_reference.size)
    rows = []
    for pose in poses:
        folder = rendered / pose
        destination = OUTPUT / pose
        destination.mkdir(exist_ok=True)
        base_path, target_path = folder / "base.png", folder / "sword-crystal.png"
        base, target = rgba(base_path), rgba(target_path)
        truth = landmarks(folder, base.size)
        grip = truth["grip"]
        marked_grip = np.array(marks[pose]["grip"])
        visibility = np.load(folder / "body-visibility.npy", allow_pickle=False)
        if visibility.shape != (base.height, base.width):
            raise ValueError(f"Visibility mask canvas mismatch for {pose}")
        reference_length = rotate_sprite(visible_reference, source, truth, scale_length=True)
        reference_width = warp_width(visible_reference, source, truth, grip)
        full_width = warp_width(unoccluded_reference, source, truth, grip)
        full_length = rotate_sprite(unoccluded_reference, source, truth, scale_length=True)
        full_profile = warp_profile(unoccluded_reference, source, truth, grip)
        variants = {
            "rig_length": (reference_length, grip, "rig-length.png"),
            "rig_width": (reference_width, grip, "rig-width.png"),
            "rig_width_unoccluded": (full_width, grip, "rig-width-unoccluded.png"),
            "rig_length_visibility": (apply_visibility(full_length, visibility), grip, "rig-length-visibility.png"),
            "rig_width_visibility": (apply_visibility(full_width, visibility), grip, "rig-width-visibility.png"),
            "rig_profile": (full_profile, grip, "rig-profile.png"),
            "rig_profile_visibility": (apply_visibility(full_profile, visibility), grip, "rig-profile-visibility.png"),
            "manual_grip_rig_width": (warp_width(visible_reference, source, truth, marked_grip), marked_grip,
                                      "manual-grip-rig-width.png"),
            "manual_grip_rig_profile": (warp_profile(visible_reference, source, truth, marked_grip), marked_grip,
                                        "manual-grip-rig-profile.png"),
        }
        comparisons = {}
        for method, (layer, point, filename) in variants.items():
            layer.save(destination / filename)
            scores = fidelity([image_tensor(layer)], [image_tensor(target)])
            comparisons[method] = {
                "alpha_iou": scores["alpha_iou"],
                "soft_target_foreground_composite_mae": scores["soft_target_foreground_composite_mae"],
                "grip_error_pixels": float(np.linalg.norm(point - grip)),
                "visible_geometry": geometry_error(layer, target, grip),
            }
        for path, name in ((base_path, "base.png"), (target_path, "target.png"),
                           (source_path, "reference.png"), (unoccluded_path, "unoccluded-reference.png")):
            (destination / name).write_bytes(path.read_bytes())
        rows.append({"pose": pose, "methods": comparisons})

    means = summarize(rows, rows[0]["methods"])
    geometry_methods = [method for method in means if method.startswith("rig_")]
    best = max(geometry_methods, key=lambda method: means[method]["mean_mask_iou"])
    # The bundle includes all comparisons, with equipment.png set to the highest-overlap method.
    chosen = best.replace("_", "-") + ".png"
    bundle = OUTPUT / "layer-review.zip"
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for pose in poses:
            folder = OUTPUT / pose
            layer = rgba(folder / chosen)
            layer.save(folder / "equipment.png")
            composite(rgba(folder / "base.png"), layer, folder / "composite.png")
            for path in sorted(folder.glob("*.png")):
                archive.write(path, path.relative_to(OUTPUT))
    with ZipFile(bundle) as archive:
        assert archive.testzip() is None
    make_preview(poses[:1] + poses[2:4] + poses[-1:], chosen, best.removeprefix("rig_").replace("_", " ").capitalize())
    report = {
        "scope": "Six existing sword swing renders, one body and camera. Exact geometry variants use Blender projections. The displayed primary equipment layer is selected descriptively on these six frames.",
        "visibility": "The unoccluded neutral sprite is warped and masked by screen rays intersecting the posed body in front of an approximate blade plane. Rendered target equipment pixels are used only for scoring.",
        "best_rig_method": best,
        "mean": means,
        "samples": rows,
        "earlier_prop_pilot_check": check_earlier_poses(),
    }
    save_json(OUTPUT / "comparison.json", report)
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
