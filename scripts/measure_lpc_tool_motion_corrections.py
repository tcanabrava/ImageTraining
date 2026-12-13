"""Fit translation corrections on the west-facing axe and reuse them across tools."""

import argparse
import json
from pathlib import Path
import shutil
from statistics import mean

import numpy as np

from equipment_fitter.data import frame, rgba, save_json
from equipment_fitter.rigid_motion import export_rigid_motion, visible_pixels
from measure_lpc_tool_side_poses import loop_interpolate, register_pose
from measure_mpfb_equipment_variations import silhouette_iou


BASELINE = Path("docs/benchmarks/lpc-tool-side-poses.json")
REVIEW_FRAMES = (1, 2, 3, 5, 6, 7)
MIDPOINTS = (2, 6)
CORRECTION_RADIUS = 2


def correct_track(track, times, indices, clean, gear, sample, size, sprite, grip):
    edits = {}
    for index in indices:
        hidden = visible_pixels(frame(clean, sample, index, size))
        approved = frame(gear, sample, index, size)
        position = np.rint(track[index, :2]).astype(int)
        pose, _ = register_pose(sprite, grip, hidden, approved, position, radius=CORRECTION_RADIUS,
                                angles=(track[index, 2],))
        edits[index] = pose[:2]
    fixed = {0: [0, 0], 4: [0, 0]}
    fixed.update({index: np.asarray(position) - track[index, :2] for index, position in edits.items()})
    keys = sorted(fixed)
    corrected = track.copy()
    corrected[:, :2] += loop_interpolate(times, keys, [fixed[index] for index in keys])
    return corrected, edits


def motion_profile(sample, size, grip, track, *, mirrored):
    return {"schema_version": 1, "frame_size": size, "source_grip_px": grip,
            "mirror_reference": mirrored, "behind_body": True,
            "frames": [{**record, "offset_px": [float(dx), float(dy)], "angle_degrees": float(angle)}
                       for record, (dx, dy, angle) in zip(sample["frames"], track, strict=True)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/lpc-rigid-tool-walk"))
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=Path("runs/lpc-tool-motion-corrections"))
    args = parser.parse_args()
    dataset = json.loads((args.dataset / "dataset.json").read_text())
    baseline = json.loads(args.baseline.read_text())
    if baseline["source_revision"] != dataset["source_revision"]:
        raise ValueError("The motion and test artwork use different source revisions")
    samples = {sample["id"]: sample for sample in dataset["samples"]}
    size = tuple(dataset["frame_size"])
    origin = baseline["allowed_inputs"]["source"]
    grip = tuple(origin["grip"])
    calibration_west = samples["axe-west"]
    track = np.asarray(baseline["views"]["axe-west"]["eased_motion"], dtype=float)
    times = np.cumsum([0, *(record["duration_ms"] for record in calibration_west["frames"])])
    clean, gear = [rgba(args.dataset / calibration_west[key]) for key in ("base", "equipment")]
    source = samples["axe-south"]
    sprite = frame(rgba(args.dataset / source["equipment"]), source, origin["frame"], size)
    tracks = {"baseline": track}
    edits = {"baseline": {}}
    for name, indices in (("two_corrections", MIDPOINTS), ("six_corrections", REVIEW_FRAMES)):
        tracks[name], edits[name] = correct_track(track, times, indices, clean, gear, calibration_west, size, sprite, grip)
    tracks["two_frame_edits"] = track.copy()
    edits["two_frame_edits"] = edits["two_corrections"]
    for index, position in edits["two_frame_edits"].items():
        tracks["two_frame_edits"][index, :2] = position

    profiles = {}
    for name, motion in tracks.items():
        for side in ("west", "east"):
            mirrored = side == "east"
            positions = motion * [-1, 1, -1] if mirrored else motion
            sample = samples[f"axe-{side}"]
            key = f"{name}-{side}"
            profiles[key] = motion_profile(sample, size, grip, positions, mirrored=mirrored)
            save_json(args.output / "profiles" / f"{key}.json", profiles[key])

    results = {}
    for item in ("axe", "hammer", "pickaxe"):
        source = samples[f"{item}-south"]
        reference = args.output / "references" / f"{item}.png"
        reference.parent.mkdir(parents=True, exist_ok=True)
        frame(rgba(args.dataset / source["equipment"]), source, origin["frame"], size).save(reference)
        for side in ("west", "east"):
            key = f"{item}-{side}"
            sample, calibration = samples[key], samples[f"axe-{side}"]
            if sample["base"] != calibration["base"] or sample["frames"] != calibration["frames"]:
                raise ValueError(f"{key} does not share the calibration body and frame layout")
            results[key] = {}
            for name in tracks:
                profile_path = args.output / "profiles" / f"{name}-{side}.json"
                out = args.output / "applied" / name / key
                export_rigid_motion(args.dataset / sample["base"], reference, profile_path, out)
                rendered = rgba(out / "equipment.png")
                target = rgba(args.dataset / sample["equipment"])
                calibration_view = item == "axe" and side == "west"
                scores = {index: silhouette_iou(frame(rendered, sample, index, size), frame(target, sample, index, size))
                          for index in REVIEW_FRAMES if not calibration_view or index not in edits[name]}
                results[key][name] = scores

    means = {key: {method: {"frames": len(scores), "iou": mean(scores.values()),
                            "matched_baseline": mean(comparisons["baseline"][index] for index in scores)}
                   for method, scores in comparisons.items() if scores}
             for key, comparisons in results.items()}
    report = {"source_revision": dataset["source_revision"], "west_axe_calibration_frames": list(REVIEW_FRAMES),
              "annotation_method": "Fit integer translation on explicitly approved axe frames with the existing angle fixed.",
              "test_scope": "The east view mirrors the west motion. Hammer and pickaxe use only their own south reference as item input.",
              "correction_radius_px": CORRECTION_RADIUS, "translation_edits_px": edits, "means": means, "scores": results}
    save_json(args.output / "summary.json", report)
    shutil.copyfile(args.dataset / "CREDITS.csv", args.output / "CREDITS.csv")
    for key, comparisons in means.items():
        for name, row in comparisons.items():
            print(f"{key:12s} {name:16s} {row['frames']} frames: {row['matched_baseline']:.4f} to {row['iou']:.4f}")


if __name__ == "__main__":
    main()
