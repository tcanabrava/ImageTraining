"""Test whether one or two approved equipment poses improve the other Mana World cels."""

import argparse
from itertools import combinations
import json
from math import cos, radians, sin
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from equipment_fitter.data import frame, rgba, save_json
from equipment_fitter.rigid_motion import render_equipment_atlas
from measure_lpc_tool_swing import SEARCH_RADIUS, fit_silhouette, translation_scores
from measure_mpfb_equipment_variations import silhouette_iou


PARENTS = ("same_action", "other_action")
METHODS = ("baseline", "shared_position", "shared_pose", "rotating_position_and_shared_angle")
TWO_APPROVAL_METHODS = ("baseline", "interpolate_and_hold", "interpolate_within")
PROTOCOL = {
    "split": "Take each source cel as the sole approved cel in turn. Score only the other three cels of the same item and side.",
    "shared_position": "Hold the existing angle on the approved cel and fit an integer displacement in the frozen search window. Apply the difference from the original offset equally to all frames.",
    "shared_pose": "Fit translation and rotation to the approved cel alone. Add the offset difference and the angle difference equally to all frames.",
    "rotating_position_and_shared_angle": "Use the same fitted pose as shared_pose. Rotate the offset difference with each baseline equipment angle relative to the approved cel, and add the same angle difference to all frames.",
    "inputs": "Calibration uses the authored silhouette of the approved cel as a simulated edit. The remaining authored silhouettes are used only for scoring. Keep the standing artwork, frame timing, source grip, and visibility rule.",
    "two_mark_split": "Use each pair of approved cels in turn and score the other two. This interpolation comparison was added after the single-approval comparison.",
    "interpolate_and_hold": "Interpolate position and rotation differences in playback time between approvals, holding the first or last difference outside the interval.",
    "interpolate_within": "Apply the same interpolation between approvals. Keep the original poses outside the bracket.",
    "approved_only": "Replace the poses of the explicitly approved cels. Whole-clip averages for this condition include the edited cels. Verify that every unmarked equipment cel is pixel-identical to the starting fit.",
}


def position_fit(reference, approved, grip, angle):
    offsets = np.arange(-SEARCH_RADIUS, SEARCH_RADIUS + 1)
    valid = np.ones(reference.size[::-1], dtype=bool)
    score = translation_scores(approved, valid, offsets, offsets)
    turned = reference.rotate(angle, Image.Resampling.NEAREST, center=grip)
    values = score(turned)
    y, x = np.unravel_index(values.argmax(), values.shape)
    return [int(offsets[x]), int(offsets[y]), angle]


def apply_correction(motion, calibrated_frame, approved_pose, *, rotate_offset=False):
    original = motion["frames"][calibrated_frame]
    dx, dy = np.asarray(approved_pose[:2]) - original["offset_px"]
    angle = approved_pose[2] - original["angle_degrees"]
    frames = []
    for cell in motion["frames"]:
        x, y = cell["offset_px"]
        if rotate_offset:
            relative = radians(cell["angle_degrees"] - original["angle_degrees"])
            c, s = cos(relative), sin(relative)
            x, y = x + c * dx + s * dy, y - s * dx + c * dy
        else:
            x, y = x + dx, y + dy
        frames.append({**cell, "offset_px": [float(x), float(y)], "angle_degrees": cell["angle_degrees"] + angle})
    return {**motion, "frames": frames}


def interpolated_motion(motion, anchors, fits, *, within_only):
    frames = motion["frames"]
    times = np.cumsum([0, *(cell["duration_ms"] for cell in frames[:-1])])
    key_frames = [frames[index] for index in anchors]
    key_times = times[list(anchors)]
    shifts = np.asarray([fits[index][:2] for index in anchors]) - [cell["offset_px"] for cell in key_frames]
    angles = np.asarray([fits[index][2] - cell["angle_degrees"] for index, cell in zip(anchors, key_frames, strict=True)])
    # Interpolate angular corrections along the shorter arc.
    angles = np.rad2deg(np.unwrap(np.deg2rad(angles)))
    corrections = [np.interp(times, key_times, values) for values in (*shifts.T, angles)]
    edited = []
    for index, (cell, dx, dy, angle) in enumerate(zip(frames, *corrections, strict=True)):
        if within_only and not anchors[0] <= index <= anchors[1]:
            edited.append(cell)
        else:
            x, y = cell["offset_px"]
            edited.append({**cell, "offset_px": [float(x + dx), float(y + dy)],
                           "angle_degrees": float(cell["angle_degrees"] + angle)})
    return {**motion, "frames": edited}


def scores(atlas, target, motion, indices):
    size = tuple(motion["frame_size"])
    return {index: silhouette_iou(frame(atlas, motion, index, size), frame(target, motion, index, size))
            for index in indices}


def export_approved_only(motion, fits, base, reference, target, baseline, output):
    frames = motion["frames"].copy()
    for index, (x, y, angle) in fits.items():
        frames[index] = {**frames[index], "offset_px": [x, y], "angle_degrees": angle}
    edited = {**motion, "frames": frames}
    atlas = render_equipment_atlas(base, reference, edited)
    size = tuple(motion["frame_size"])
    for index in set(range(len(frames))) - fits.keys():
        if frame(atlas, motion, index, size).tobytes() != frame(baseline, motion, index, size).tobytes():
            raise ValueError(f"An approved-only correction changed unmarked frame {index}")
    output.mkdir(parents=True, exist_ok=True)
    atlas.save(output / "approved-only-equipment.png")
    save_json(output / "approved-only-motion.json", edited)
    return mean(scores(atlas, target, motion, range(len(frames))).values())


def evaluate(case, directory, output):
    base, reference, target = (rgba(directory / f"{name}.png") for name in ("base", "reference", "target"))
    motions = {prior: json.loads((directory / f"{prior}-motion.json").read_text()) for prior in PARENTS}
    original = motions[PARENTS[0]]
    grip = tuple(original["source_grip_px"])
    size = tuple(original["frame_size"])
    indices = range(len(original["frames"]))
    if len(indices) != len(case["target_cels"]):
        raise ValueError(f"{directory.name} doesn't match the archived benchmark cels")
    valid = np.ones(reference.size[::-1], dtype=bool)
    one_approval = {prior: {} for prior in PARENTS}
    fits = {}
    for anchor in indices:
        approved = frame(target, original, anchor, size)
        fitted = fit_silhouette([("stand", reference)], approved, valid, grip)["pose"]
        fits[anchor] = fitted
        unmarked = [index for index in indices if index != anchor]
        for prior, motion in motions.items():
            shift = position_fit(reference, approved, grip, motion["frames"][anchor]["angle_degrees"])
            variants = {
                "baseline": motion,
                "shared_position": apply_correction(motion, anchor, shift),
                "shared_pose": apply_correction(motion, anchor, fitted),
                "rotating_position_and_shared_angle": apply_correction(motion, anchor, fitted, rotate_offset=True),
            }
            rendered = {name: render_equipment_atlas(base, reference, record) for name, record in variants.items()}
            held_out = {name: scores(atlas, target, motion, unmarked) for name, atlas in rendered.items()}
            reported_baseline = [case["visible_iou"][prior][str(index)] for index in unmarked]
            if not np.allclose(list(held_out["baseline"].values()), reported_baseline, atol=1e-10):
                raise ValueError(f"The exported {prior} motion disagrees with the original benchmark")
            anchor_scores = {name: scores(atlas, target, motion, [anchor])[anchor] for name, atlas in rendered.items()}
            dest = output / prior / f"approval-{anchor + 1}"
            clip_iou = export_approved_only(motion, {anchor: fitted}, base, reference, target, rendered["baseline"], dest)
            one_approval[prior][anchor] = {"approved_source_cel": case["target_cels"][anchor],
                                           "approved_frame_iou": anchor_scores, "held_out_ious": held_out,
                                           "approved_only_whole_clip_iou": clip_iou}
            for name in METHODS[1:]:
                rendered[name].save(dest / f"{name}-equipment.png")
                save_json(dest / f"{name}-motion.json", variants[name])
    two_approvals = {}
    for prior, motion in motions.items():
        two_approvals[prior] = {}
        untouched = render_equipment_atlas(base, reference, motion)
        for anchors in combinations(indices, 2):
            unmarked = [index for index in indices if index not in anchors]
            plans = {
                "interpolate_and_hold": interpolated_motion(motion, anchors, fits, within_only=False),
                "interpolate_within": interpolated_motion(motion, anchors, fits, within_only=True),
            }
            held_out = {"baseline": scores(untouched, target, motion, unmarked)}
            for label, edited in plans.items():
                atlas = render_equipment_atlas(base, reference, edited)
                held_out[label] = scores(atlas, target, edited, unmarked)
            fold = f"{anchors[0]}-{anchors[1]}"
            dest = output / prior / f"approvals-{anchors[0] + 1}-{anchors[1] + 1}"
            clip_iou = export_approved_only(motion, {i: fits[i] for i in anchors}, base, reference, target, untouched, dest)
            two_approvals[prior][fold] = {"approved_source_cels": [case["target_cels"][i] for i in anchors],
                                         "bracketed_indices": [i for i in unmarked if anchors[0] < i < anchors[1]],
                                         "held_out_ious": held_out, "approved_only_whole_clip_iou": clip_iou}
    return {"one_approval": one_approval, "two_approvals": two_approvals}


def summarize(trials, methods, *, bracketed_only=False):
    result = {}
    for method in methods:
        pairs = [(score, trial["held_out_ious"]["baseline"][index]) for trial in trials
                 for index, score in trial["held_out_ious"][method].items()
                 if not bracketed_only or index in trial["bracketed_indices"]]
        result[method] = {"mean_iou": mean(score for score, _ in pairs),
                          "scores": len(pairs),
                          "improved": sum(score - baseline > 1e-10 for score, baseline in pairs),
                          "worse": sum(baseline - score > 1e-10 for score, baseline in pairs)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/mana-world-chop-transfer"))
    parser.add_argument("--output", type=Path, default=Path("runs/mana-world-sparse-corrections"))
    args = parser.parse_args()
    archived = json.loads((args.input / "summary.json").read_text())
    results = {key: evaluate(row, args.input / key, args.output / key) for key, row in archived["results"].items()}
    one_approval = {prior: [trial for row in results.values() for trial in row["one_approval"][prior].values()]
                    for prior in PARENTS}
    two_approvals = {prior: [trial for row in results.values() for trial in row["two_approvals"][prior].values()]
                     for prior in PARENTS}
    aggregate = {
        "one_approval": {prior: summarize(trials, METHODS) for prior, trials in one_approval.items()},
        "two_approvals": {prior: summarize(trials, TWO_APPROVAL_METHODS) for prior, trials in two_approvals.items()},
        "bracketed_only": {prior: summarize(trials, TWO_APPROVAL_METHODS, bracketed_only=True)
                           for prior, trials in two_approvals.items()},
    }
    whole_clip = {prior: {"one_approval": mean(trial["approved_only_whole_clip_iou"] for trial in one_approval[prior]),
                         "two_approvals": mean(trial["approved_only_whole_clip_iou"] for trial in two_approvals[prior])}
                  for prior in PARENTS}
    approved_ious = {prior: {method: mean(trial["approved_frame_iou"][method] for trial in trials)
                             for method in METHODS} for prior, trials in one_approval.items()}
    report = {"source_revision": archived["source_revision"], "protocol": PROTOCOL,
              "unique_scored_cels": archived["scored_cels"],
              "approved_frame_mean_iou": approved_ious, "approved_only_whole_clip_mean_iou": whole_clip,
              "means": aggregate, "results": results}
    save_json(args.output / "summary.json", report)
    print(json.dumps({"held_out": aggregate, "approved_only_whole_clip": whole_clip}, indent=2))


if __name__ == "__main__":
    main()
