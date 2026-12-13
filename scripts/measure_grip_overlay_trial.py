"""Score visually adjusted overlays on the two target-free annotation clips."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from equipment_fitter.data import rgba, save_json
from measure_mpfb_sword_anchor_density import alpha_mask, mask_iou, summary
from measure_mpfb_sword_keyframes import interpolate_cubic
from measure_mpfb_sword_visibility import apply_visibility, blade_profile, landmarks, warp_profile
from run_grip_editor import TRIAL_MOTIONS, Tracker


OUTPUT = Path("runs/grip-overlay-trial")
SIZE = (384, 384)
ANCHORS = ("windup", "raise", "start", "mid", "follow", "recover")
INPUT = Path("configs/mpfb-sword-overlay-trial-marks.json")


def grip_from_hand(reference_points, frame_points, seated_grip):
    # Fit a 2D translation, rotation, and uniform scale to three visible points.
    before = reference_points[:, 0] + 1j * reference_points[:, 1]
    after = frame_points[:, 0] + 1j * frame_points[:, 1]
    centered = before - before.mean()
    rotation_scale = np.vdot(centered, after - after.mean()) / np.vdot(centered, centered).real
    predicted = after.mean() + centered * rotation_scale
    if not 0.65 <= abs(rotation_scale) <= 1.55 or max(abs(predicted - after)) > 3:
        return None
    grip = after.mean() + (complex(*seated_grip) - before.mean()) * rotation_scale
    return np.array([grip.real, grip.imag])


def manual_blade_guides(source, anchor_points, tips, poses, times):
    # The editor interpolates angle along the shorter arc and length linearly.
    vectors = np.array([tips[pose] for pose in ANCHORS]) - anchor_points
    angles = np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0]))
    lengths = np.linalg.norm(vectors, axis=1)
    angles = np.interp(np.arange(len(poses)), times, angles)
    lengths = np.interp(np.arange(len(poses)), times, lengths)
    source_width = np.linalg.norm(blade_profile(source)[:, 1])
    result = {}
    for pose, angle, length in zip(poses, angles, lengths):
        axis = np.array([np.cos(angle), np.sin(angle)])
        result[pose] = {"guard": np.zeros(2), "tip": length * axis,
                        "blade_edge": source_width * np.array([-axis[1], axis[0]]), "blade_face": np.zeros(2)}
    return result


def save_review(output, base, layers, filename):
    canvas = Image.new("RGB", (base.width * len(layers), base.height + 30), "#eef2ed")
    draw = ImageDraw.Draw(canvas)
    for index, (label, caption, layer) in enumerate(layers):
        layer.save(output / f"{label}.png")
        composite = Image.alpha_composite(base, layer)
        x = base.width * index
        canvas.paste(composite, (x, 30), composite)
        draw.text((x + 10, 9), caption, fill="#233444")
    canvas.save(output / filename)


def measure(tracker, motion, marked):
    root = Path(f"runs/mpfb-sword-{motion}-inbetweens-3-384px-editor")
    poses = json.loads((root / "poses.json").read_text())["poses"][1:]
    folders = [root / "renders" / pose for pose in poses]
    images = [rgba(folder / "base.png") for folder in folders]
    neutral = root / "renders/neutral"
    reference = rgba(neutral / "unoccluded-reference.png")
    source = landmarks(neutral, SIZE)
    if reference.size != SIZE or any(image.size != SIZE for image in images):
        raise ValueError(f"Expected a native 384 px canvas for {motion}.")
    times = np.array([poses.index(pose) for pose in ANCHORS])
    anchor_points = np.array([marked["grips"][pose] for pose in ANCHORS])
    shifts = {"shared_guides": np.array(marked["windup_overlay_shift"]),
              "visual_guides": np.array(marked["windup_visual_guide_shift"])}

    hand_points = np.asarray(marked["windup_hand_points"])
    start = perf_counter()
    track, visible = tracker.track_points(images, [(times[0], *point) for point in hand_points])
    tracking_seconds = perf_counter() - start
    manual = manual_blade_guides(source, anchor_points, marked["blade_tips"], poses, times)
    rows = []
    for index, (pose, folder) in enumerate(zip(poses, folders)):
        if pose in ANCHORS:
            continue
        ordinary = interpolate_cubic(index, times, anchor_points)
        truth = landmarks(folder, SIZE)
        target = apply_visibility(rgba(folder / "unoccluded-equipment.png"), np.load(folder / "body-visibility.npy"))
        mask = alpha_mask(target)
        scores, used_hand_track = {}, {}
        previews = {}
        for guide_mode, guide in (("shared_guides", truth), ("visual_guides", manual[pose])):
            shift = shifts[guide_mode]
            shifted = ordinary + shift
            seated = anchor_points.copy()
            seated[0] += shift
            hand_grip = None
            if visible[index].all() and np.isfinite(track[index]).all():
                hand_grip = grip_from_hand(hand_points, track[index], seated[0])
            use_hand = hand_grip is not None and np.linalg.norm(shifted - hand_grip) <= 8
            used_hand_track[guide_mode] = bool(use_hand)
            grips = {
                "ordinary": ordinary,
                "seated_frame": interpolate_cubic(index, times, seated),
                "shifted": shifted,
                "tracked_hand": (shifted + hand_grip) / 2 if use_hand else shifted,
                "exact_grip": truth["grip"],
            }
            layers = {label: warp_profile(reference, source, guide, grip) for label, grip in grips.items()}
            scores[guide_mode] = {
                label: {"mask_iou": mask_iou(layer, mask),
                        "grip_error_pixels": float(np.linalg.norm(grips[label] - truth["grip"]))}
                for label, layer in layers.items()
            }
            if pose == "start-to-mid-2":
                previews[guide_mode] = layers
        if previews:
            output = OUTPUT / motion
            output.mkdir(parents=True, exist_ok=True)
            (output / "base.png").write_bytes((folder / "base.png").read_bytes())
            shared = previews["shared_guides"]
            target_panel = ("target", "Blender target", target)
            save_review(output, images[index], (
                ("ordinary", "Ordinary marks", shared["ordinary"]),
                ("shifted", "Apply grip shift", shared["shifted"]),
                ("tracked_hand", "Track hand points", shared["tracked_hand"]),
                target_panel,
            ), "preview.png")
            save_review(output, images[index], (
                ("exact_grip_visual_guides", "Exact grip, visual blade guides", previews["visual_guides"]["exact_grip"]),
                ("exact_grip_shared_guides", "Exact grip, Blender blade guides", shared["exact_grip"]),
                target_panel,
            ), "blade-guides.png")
        rows.append({"frame": pose, "used_hand_track": used_hand_track, "scores": scores})
    return {
        "scored_frames": len(rows),
        "frames_using_hand_track": {mode: sum(row["used_hand_track"][mode] for row in rows) for mode in shifts},
        "tracking_seconds": round(tracking_seconds, 2),
        "mean": {mode: {label: summary([row["scores"][mode][label] for row in rows])
                        for label in rows[0]["scores"][mode]} for mode in rows[0]["scores"]},
        "rows": rows,
    }


def main():
    notes = json.loads(INPUT.read_text())
    tracker = Tracker("cpu", resolution=SIZE)
    report = {
        "scope": "Two new synthetic clips and body profiles. Six visual marks per clip, chosen by one assistant. "
                 "The windup corrections were selected for each guide mode from composite previews with targets hidden. "
                 "Measures on the same 15 unmarked frames per clip. No human annotation times were collected.",
        "visual_guides": "One blade angle and length guessed from the clean character and equipment reference for "
                         "each marked frame. The width is fixed to the reference.",
        "hand_track": "CoTracker3 tracks the wrist and two knuckle points from the windup at 384 px. A similarity "
                      "fit proposes a grip where all points are visible and agree. Average with the shifted prior "
                      "within 8 px and use the shifted prior elsewhere.",
        "motions": {},
    }
    for motion in TRIAL_MOTIONS:
        result = measure(tracker, motion, notes[motion])
        report["motions"][motion] = result
        print(f"{motion}: hand track counts {result['frames_using_hand_track']} of {result['scored_frames']} frames "
              f"({result['tracking_seconds']} s CPU)", flush=True)
        for mode, scores in result["mean"].items():
            for label, score in scores.items():
                print(f"  {mode:14} {label:14} {score['mask_iou']:.4f} IoU, "
                      f"{score['grip_error_pixels']:.2f} px grip error", flush=True)
    save_json(OUTPUT / "comparison.json", report)


if __name__ == "__main__":
    main()
