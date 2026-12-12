"""Measure sparse 2D grip marks and temporal interpolation over a sword swing."""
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
from measure_mpfb_sword_grip import silhouette_grip
from measure_mpfb_sword_swing import MARKS
from measure_mpfb_sword_visibility import landmarks, warp_profile
from measure_mpfb_sword_warp import composite

ROOT = Path("runs/mpfb-sword-swing-inbetweens-3")
OUTPUT = ROOT / "sparse-grip-review"
ANCHORS = ("windup", "raise", "follow", "recover")
METHODS = {
    "silhouette": "silhouette.png",
    "linear": "linear.png",
    "cubic": "cubic.png",
    "cubic_exact_marks": "cubic-exact-marks.png",
    "rig_grip": "rig.png",
}


def interpolate_linear(t, times, points):
    return np.array([np.interp(t, times, coordinate) for coordinate in points.T])


def interpolate_cubic(t, times, points):
    index = min(int(np.searchsorted(times, t, side="right")) - 1, len(times) - 2)
    span = times[index + 1] - times[index]
    s = (t - times[index]) / span
    slope = np.diff(points, axis=0) / np.diff(times)[:, None]
    neighbors = (slope[:-1] + slope[1:]) / 2
    tangents = np.vstack((slope[0], neighbors, slope[-1]))
    a, b = points[index:index + 2]
    m, n = tangents[index:index + 2] * span
    return (
        (2 * s**3 - 3 * s**2 + 1) * a + (s**3 - 2 * s**2 + s) * m
        + (-2 * s**3 + 3 * s**2) * b + (s**3 - s**2) * n
    )


def compare(layer, target, point, truth):
    metrics = fidelity([image_tensor(layer)], [image_tensor(target)])
    return {"grip_error_pixels": float(np.linalg.norm(point - truth)),
            "mask_iou": metrics["alpha_iou"],
            "foreground_error": metrics["soft_target_foreground_composite_mae"]}


def averages(rows, methods):
    return {method: {
        key: mean(row["scores"][method][key] for row in rows)
        for key in ("grip_error_pixels", "mask_iou", "foreground_error")
    } for method in methods}


def make_preview(poses, chosen):
    titles = ("Clean base", "Silhouette grip", "Sparse marks and interpolation", "Exact grip", "Blender target")
    canvas = Image.new("RGB", (192 * len(titles), 24 + 192 * len(poses)), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(titles):
        draw.text((col * 192 + 8, 8), title, fill="#233444")
    for row, pose in enumerate(poses):
        folder = OUTPUT / pose
        base = rgba(folder / "base.png")
        paths = ("silhouette.png", chosen, "rig.png", "target.png")
        images = [base, *(Image.alpha_composite(base, rgba(folder / path)) for path in paths)]
        for col, image in enumerate(images):
            tile = image.resize((192, 192), Image.Resampling.NEAREST)
            canvas.paste(tile, (col * 192, 24 + row * 192), tile)
        draw.text((9, 28 + row * 192), pose, fill="#233444")
    canvas.save(OUTPUT / "preview.png")


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    metadata = json.loads((ROOT / "poses.json").read_text())
    marks = json.loads(MARKS.read_text())
    time = metadata["frame_times"]
    key_poses = set(metadata["key_poses"])
    points = np.array([marks[name]["grip"] for name in ANCHORS])
    times = np.array([time[name] for name in ANCHORS])
    neutral = ROOT / "renders/neutral"
    reference_path = neutral / "sword-crystal.png"
    reference = rgba(reference_path)
    source = landmarks(neutral, reference.size)
    exact_keyframes = np.array([
        landmarks(ROOT / "renders" / pose, reference.size)["grip"] for pose in ANCHORS
    ])
    dense_keys = metadata["key_poses"][1:]
    dense_times = np.array([time[pose] for pose in dense_keys])
    dense_points = np.array([
        landmarks(ROOT / "renders" / pose, reference.size)["grip"] for pose in dense_keys
    ])
    silhouette_offset = source["grip"] - silhouette_grip(rgba(neutral / "base.png"), source["grip"])
    rows = []
    for pose in metadata["poses"][1:]:
        if pose in ANCHORS:
            continue
        folder = ROOT / "renders" / pose
        destination = OUTPUT / pose
        destination.mkdir(exist_ok=True)
        base_path, target_path = folder / "base.png", folder / "sword-crystal.png"
        base, target = rgba(base_path), rgba(target_path)
        truth = landmarks(folder, base.size)
        grips = {
            "silhouette": silhouette_grip(base, source["grip"]) + silhouette_offset,
            "linear": interpolate_linear(time[pose], times, points),
            "cubic": interpolate_cubic(time[pose], times, points),
            "cubic_exact_marks": interpolate_cubic(time[pose], times, exact_keyframes),
            "rig_grip": truth["grip"],
        }
        paths = METHODS.copy()
        if pose not in key_poses:
            grips["cubic_six_exact_marks"] = interpolate_cubic(time[pose], dense_times, dense_points)
            paths["cubic_six_exact_marks"] = "cubic-six-exact-marks.png"
        if pose in marks:
            grips["individual_mark"] = np.array(marks[pose]["grip"])
            paths["individual_mark"] = "individual-mark.png"
        scores = {}
        for method, point in grips.items():
            layer = warp_profile(reference, source, truth, point)
            layer.save(destination / paths[method])
            scores[method] = compare(layer, target, point, truth["grip"])
        for path, name in ((base_path, "base.png"), (target_path, "target.png"),
                           (reference_path, "reference.png")):
            (destination / name).write_bytes(path.read_bytes())
        rows.append({"pose": pose, "frame": time[pose], "scores": scores})
    inbetweens = [row for row in rows if row["pose"] not in key_poses]
    crossings = [row for row in rows if row["pose"] in key_poses]
    mean_inbetweens = averages(inbetweens, (*METHODS, "cubic_six_exact_marks"))
    best = max(("linear", "cubic"), key=lambda method: mean_inbetweens[method]["mask_iou"])
    chosen = METHODS[best]
    bundle = OUTPUT / "layer-review.zip"
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for row in rows:
            folder = OUTPUT / row["pose"]
            layer = rgba(folder / chosen)
            layer.save(folder / "equipment.png")
            composite(rgba(folder / "base.png"), layer, folder / "composite.png")
            for path in sorted(folder.glob("*.png")):
                archive.write(path, path.relative_to(OUTPUT))
    with ZipFile(bundle) as archive:
        assert archive.testzip() is None
    make_preview(("start", "start-to-mid-2", "mid"), chosen)
    report = {
        "scope": "One synthetic sword swing on one body. The width, length and angle guides are projected from Blender for all methods. Only the grip source changes.",
        "anchors": dict(zip(ANCHORS, points.tolist())),
        "anchor_choice": "Four individually marked poses were retained after inspection of the original swing. The two troublesome crossing frames had no input marks in the interpolation conditions.",
        "dense_control": "On generated in-between frames only, cubic interpolation is also tested with exact Blender grips on all six original poses.",
        "selected_interpolation": best,
        "inbetween_frames": len(inbetweens),
        "crossing_keyframes": len(crossings),
        "inbetween_mean": mean_inbetweens,
        "crossing_mean": averages(crossings, (*METHODS, "individual_mark")),
        "samples": rows,
    }
    save_json(OUTPUT / "comparison.json", report)
    print(json.dumps({key: report[key] for key in ("selected_interpolation", "inbetween_mean", "crossing_mean")}, indent=2))


if __name__ == "__main__":
    main()
