"""Compare visual grip marks from the 96 px and 384 px sword demos."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from equipment_fitter.data import rgba, save_json
from measure_mpfb_sword_anchor_density import LAYOUTS, alpha_mask, mask_iou, summary
from measure_mpfb_sword_keyframes import interpolate_cubic
from measure_mpfb_sword_visibility import apply_visibility, landmarks, warp_profile


SIZE = (384, 384)
FOUR = LAYOUTS["four_marks"]
SIX = LAYOUTS["six_marks_near_crossing"]
EIGHT = (*SIX, "start-to-mid-1", "start-to-mid-3")
OUTPUT = Path("runs/grip-native-marks")
PREVIEW_POSE = "start-to-mid-2"
CALIBRATION_POSE = "windup"


def measure(motion, old_marks, native_marks):
    root = Path(f"runs/mpfb-sword-{motion}-inbetweens-3-384px-editor")
    poses = json.loads((root / "poses.json").read_text())["poses"][1:]
    frame_index = {pose: i for i, pose in enumerate(poses)}
    renders = root / "renders"
    guides = {pose: landmarks(renders / pose, SIZE) for pose in poses}
    reference = rgba(renders / "neutral/unoccluded-reference.png")
    source = landmarks(renders / "neutral", reference.size)
    if reference.size != SIZE:
        raise ValueError(f"Expected a native 384 px render for {motion}.")

    previous = {pose: 4 * np.asarray(mark) for pose, mark in old_marks.items()}
    exact = {pose: guides[pose]["grip"] for pose in poses}
    # Simulate one artist-verified correction. No evaluated frame supplies grips.
    offset = exact[CALIBRATION_POSE] - native_marks[CALIBRATION_POSE]
    calibrated = {pose: np.asarray(mark) + offset for pose, mark in native_marks.items()}
    conditions = {
        "old_four": (FOUR, previous),
        "old_six": (SIX, previous),
        "native_four": (FOUR, native_marks),
        "native_six": (SIX, native_marks),
        "native_eight": (EIGHT, native_marks),
        "calibrated_six": (SIX, calibrated),
        "calibrated_eight": (EIGHT, calibrated),
        "rig_eight": (EIGHT, exact),
        "rig_every_frame": (poses, exact),
    }
    tracks = {}
    for label, (anchors, marks) in conditions.items():
        keys = sorted(anchors, key=frame_index.__getitem__)
        tracks[label] = (np.array([frame_index[key] for key in keys]), np.array([marks[key] for key in keys]))
    scores = {label: [] for label in tracks}
    preview = {}
    scored = [pose for pose in poses if pose not in EIGHT]
    for pose in scored:
        folder = renders / pose
        visibility = np.load(folder / "body-visibility.npy", allow_pickle=False)
        target = apply_visibility(rgba(folder / "unoccluded-equipment.png"), visibility)
        mask = alpha_mask(target)
        guide = guides[pose]
        for label, (times, points) in tracks.items():
            grip = interpolate_cubic(frame_index[pose], times, points)
            layer = warp_profile(reference, source, guide, grip)
            scores[label].append({
                "frame": pose,
                "mask_iou": mask_iou(layer, mask),
                "grip_error_pixels": float(np.linalg.norm(grip - guide["grip"])),
            })
            if pose == PREVIEW_POSE:
                preview[label] = layer
        if pose == PREVIEW_POSE:
            preview["target"] = target
    save_preview(motion, renders / PREVIEW_POSE / "base.png", preview)
    return {
        "scored_frames": scored,
        "calibration_offset_pixels": offset.tolist(),
        "mean": {label: summary(rows) for label, rows in scores.items()},
        "frame_scores": scores,
    }


def save_preview(motion, base_path, layers):
    output = OUTPUT / motion
    output.mkdir(parents=True, exist_ok=True)
    (output / "base.png").write_bytes(base_path.read_bytes())
    base = rgba(base_path)
    panels = (("old_six", "Six marks from 96 px"), ("native_six", "Six marks at 384 px"),
              ("calibrated_six", "Six marks with one simulated correction"), ("target", "Blender target"))
    canvas = Image.new("RGB", (SIZE[0] * len(panels), SIZE[1] + 30), "#eef2ed")
    draw = ImageDraw.Draw(canvas)
    for i, (key, title) in enumerate(panels):
        layer = layers[key]
        layer.save(output / f"{key}.png")
        composite = Image.alpha_composite(base, layer)
        x = i * SIZE[0]
        canvas.paste(composite, (x, 30), composite)
        draw.text((x + 12, 9), title, fill="#233444")
    canvas.save(output / "preview.png")


def main():
    old_marks = json.loads(Path("configs/mpfb-sword-fresh-grip-marks.json").read_text())
    native_marks = json.loads(Path("configs/mpfb-sword-native-grip-marks.json").read_text())
    report = {
        "scope": "Two existing 384 px demo clips. The older 96 px visual marks are scaled to the native canvas. "
                 "New marks were placed visually on clean native frames. All fitted variants use the same blade "
                 "guides from Blender and no body mask. The target uses the renderer's approximate body "
                 "visibility mask. Scoring excludes every visually marked frame.",
        "calibration": "Post-hoc diagnostic. Translate every native mark by the difference between the visual "
                       "and rig grip on windup, the first annotated frame in each clip.",
        "motions": {motion: measure(motion, old_marks[motion], marks) for motion, marks in native_marks.items()},
    }
    save_json(OUTPUT / "comparison.json", report)
    for motion, results in report["motions"].items():
        print(motion)
        for label, scores in results["mean"].items():
            print(f"  {label:16} {scores['mask_iou']:.4f} IoU, {scores['grip_error_pixels']:.2f} px grip error")


if __name__ == "__main__":
    main()
