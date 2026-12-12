"""Measure where extra grip marks help and how sensitive they are to annotation error."""
import argparse
import json
from itertools import chain
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from equipment_fitter.data import rgba, save_json
from measure_mpfb_sword_keyframes import ANCHORS, ROOT, interpolate_cubic
from measure_mpfb_sword_visibility import landmarks, warp_profile
from measure_mpfb_sword_warp import composite

LAYOUTS = {
    "four_marks": ANCHORS,
    "six_marks_away_from_crossing": (*ANCHORS, "windup-to-raise-2", "follow-to-recover-2"),
    "six_marks_near_crossing": (*ANCHORS, "start", "mid"),
}
NOISE_RADII = (0, 0.5, 1, 2)
REPEATS = 24


def alpha_mask(image):
    return np.asarray(image.getchannel("A")) >= 128


def mask_iou(prediction, truth):
    predicted = alpha_mask(prediction)
    union = np.count_nonzero(predicted | truth)
    return np.count_nonzero(predicted & truth) / union if union else 1.0


def track(name, time, guides, offsets):
    keys = sorted(LAYOUTS[name], key=time.__getitem__)
    times = np.array([time[pose] for pose in keys])
    points = np.array([guides[pose]["grip"] + offsets[pose] for pose in keys])
    return times, points


def evaluate(layout, time, guides, offsets, frames, source, reference, targets):
    times, points = track(layout, time, guides, offsets)
    rows = []
    for frame in frames:
        estimated = interpolate_cubic(time[frame], times, points)
        guide = guides[frame]
        prediction = warp_profile(reference, source, guide, estimated)
        rows.append({
            "frame": frame,
            "grip_error_pixels": float(np.linalg.norm(estimated - guide["grip"])),
            "mask_iou": mask_iou(prediction, targets[frame]),
        })
    return rows


def summary(rows):
    return {key: mean(row[key] for row in rows) for key in ("grip_error_pixels", "mask_iou")}


def preview(root, poses):
    headers = ("Clean base", "Four marks", "Extra marks in outer poses", "Extra marks in middle poses", "Blender target")
    canvas = Image.new("RGB", (192 * len(headers), 25 + 192 * len(poses)), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for col, header in enumerate(headers):
        draw.text((col * 192 + 8, 8), header, fill="#233444")
    for row, name in enumerate(poses):
        folder = root / name
        base = rgba(folder / "base.png")
        paths = ("four-marks.png", "away-from-crossing.png", "equipment.png", "target.png")
        images = [base, *(Image.alpha_composite(base, rgba(folder / filename)) for filename in paths)]
        for col, image in enumerate(images):
            tile = image.resize((192, 192), Image.Resampling.NEAREST)
            canvas.paste(tile, (col * 192, 25 + row * 192), tile)
        draw.text((8, 29 + row * 192), name, fill="#233444")
    canvas.save(root / "preview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    output = args.root / "anchor-placement-review"
    output.mkdir(exist_ok=True)
    metadata = json.loads((args.root / "poses.json").read_text())
    time = metadata["frame_times"]
    rendered = args.root / "renders"
    neutral = rendered / "neutral"
    reference_path = neutral / "sword-crystal.png"
    reference = rgba(reference_path)
    source = landmarks(neutral, reference.size)
    keys = set(chain.from_iterable(LAYOUTS.values()))
    frames = [pose for pose in metadata["poses"][1:] if pose not in keys]
    crossing = [pose for pose in frames if time["raise"] < time[pose] < time["follow"]]
    guides = {pose: landmarks(rendered / pose, reference.size) for pose in keys.union(frames)}
    masks = {pose: alpha_mask(rgba(rendered / pose / "sword-crystal.png")) for pose in frames}
    # Reuse the same errors at shared marks and across layouts in each trial.
    rng = np.random.default_rng(42)
    ordered_keys = sorted(keys, key=time.__getitem__)
    angles = rng.uniform(0, 2 * np.pi, (REPEATS, len(keys)))
    radii = np.sqrt(rng.uniform(size=angles.shape))
    unit_offsets = radii[..., None] * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    results, exact_scores = {}, {}
    for radius in NOISE_RADII:
        results[str(radius)] = {}
        for layout in LAYOUTS:
            rows = []
            for trial in unit_offsets[:1] if radius == 0 else unit_offsets:
                offsets = dict(zip(ordered_keys, radius * trial))
                rows.extend(evaluate(layout, time, guides, offsets, frames, source, reference, masks))
            results[str(radius)][layout] = {
                "all": summary(rows),
                "crossing": summary([row for row in rows if row["frame"] in crossing]),
            }
            if radius == 0:
                exact_scores[layout] = rows
    exact_offsets = {key: np.zeros(2) for key in keys}
    tracks = {name: track(name, time, guides, exact_offsets) for name in LAYOUTS}
    with ZipFile(output / "layer-review.zip", "w", ZIP_DEFLATED) as archive:
        for frame in frames:
            source_folder = rendered / frame
            folder = output / frame
            folder.mkdir(exist_ok=True)
            base_path = source_folder / "base.png"
            target_path = source_folder / "sword-crystal.png"
            for path, name in ((base_path, "base.png"), (target_path, "target.png"),
                               (reference_path, "reference.png")):
                (folder / name).write_bytes(path.read_bytes())
            paths = ("four-marks.png", "away-from-crossing.png", "equipment.png")
            for filename, (times, points) in zip(paths, tracks.values()):
                grip = interpolate_cubic(time[frame], times, points)
                warp_profile(reference, source, guides[frame], grip).save(folder / filename)
            composite(rgba(base_path), rgba(folder / "equipment.png"), folder / "composite.png")
            for path in sorted(folder.glob("*.png")):
                archive.write(path, path.relative_to(output))
    with ZipFile(output / "layer-review.zip") as archive:
        assert archive.testzip() is None
    preview(output, ("raise-to-start-2", "start-to-mid-2", "mid-to-follow-2"))
    report = {
        "scope": "One existing synthetic swing. All methods use the same Blender-projected blade angle, length, and width. Frames serving as anchors in any condition are omitted from scoring.",
        "motion": metadata.get("motion", "swing"),
        "layout_choice": (
            "The original layout was chosen from poses where the hand crosses the torso."
            if metadata.get("motion", "swing") == "swing"
            else "The middle-phase and outer-phase anchor frames were fixed from the original protocol before rendering this motion."
        ),
        "annotation_model": "Blender grip projections simulate exact marks. In noisy trials, a reproducible uniform offset in a disk is applied to each marked grip, shared across layouts.",
        "noise_trials_per_radius": REPEATS,
        "layouts": LAYOUTS,
        "scored_frames": frames,
        "crossing_frames": crossing,
        "means_by_noise_radius_pixels": results,
        "exact_mark_frame_scores": exact_scores,
    }
    save_json(output / "comparison.json", report)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
