"""Transfer a calibrated LPC tool walk to a second body with sparse position edits."""

import argparse
import json
from pathlib import Path
import shutil
from statistics import mean

import numpy as np

from equipment_fitter.data import frame, rgba, save_json
from equipment_fitter.rigid_motion import behind_body, motion_layout, pose_layer, render_equipment_atlas, visible_pixels
from measure_lpc_grip_translation import displacements
from measure_lpc_tool_motion_corrections import REVIEW_FRAMES, motion_profile
from measure_lpc_tool_side_poses import loop_interpolate, register_pose
from measure_mpfb_equipment_variations import silhouette_iou


ROOT_PROFILE = Path("runs/lpc-tool-motion-corrections/profiles/six_corrections-west.json")
ANCHORS = (0, 4)
SEARCH_RADIUS = 4


def load_manifest(root):
    manifest = json.loads((root / "dataset.json").read_text())
    return manifest, {sample["id"]: sample for sample in manifest["samples"]}


def reference(root, samples, item, size):
    sample = samples[f"{item}-south"]
    return frame(rgba(root / sample["equipment"]), sample, sample["reference_frame"], size)


def compare_body_placement(track, times, base, equipment, sample, size, sprite, grip):
    def fit_shift(index, offset):
        hidden = visible_pixels(frame(base, sample, index, size))
        fitted = behind_body(pose_layer(sprite, grip, track[index] + [*offset, 0]), hidden)
        return silhouette_iou(fitted, frame(equipment, sample, index, size))

    candidates = displacements(SEARCH_RADIUS)
    single = max(candidates, key=lambda offset: fit_shift(ANCHORS[0], offset))
    shared = max(candidates, key=lambda offset: mean(fit_shift(index, offset) for index in ANCHORS))
    two = [max(candidates, key=lambda offset: fit_shift(index, offset)) for index in ANCHORS]
    # This dense comparison uses every west axe frame as calibration.
    corrections = []
    for index, pose in enumerate(track):
        hidden = visible_pixels(frame(base, sample, index, size))
        approved = frame(equipment, sample, index, size)
        position = np.rint(pose[:2]).astype(int)
        fitted, _ = register_pose(sprite, grip, hidden, approved, position, radius=SEARCH_RADIUS, angles=(pose[2],))
        corrections.append(fitted[:2])
    profiles = {"reuse": track, "one_frame_shift": track + [*single, 0], "two_frame_shift": track + [*shared, 0]}
    profiles["two_frame_interpolation"] = np.column_stack((track[:, :2] + loop_interpolate(times, ANCHORS, two), track[:, 2]))
    profiles["dense_translation"] = np.column_stack((corrections, track[:, 2]))
    return profiles, {"one_frame_shift": single, "two_frame_shift": shared, "two_frame_interpolation": two}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/lpc-rigid-tool-walk"))
    parser.add_argument("--target", type=Path, default=Path("data/lpc-tool-walk-female"))
    parser.add_argument("--profile", type=Path, default=ROOT_PROFILE)
    parser.add_argument("--output", type=Path, default=Path("runs/lpc-tool-body-transfer"))
    args = parser.parse_args()
    source, source_samples = load_manifest(args.source)
    target, target_samples = load_manifest(args.target)
    motion = json.loads(args.profile.read_text())
    size = tuple(motion["frame_size"])
    if source["source_revision"] != target["source_revision"] or any(tuple(data["frame_size"]) != size for data in (source, target)):
        raise ValueError("Compare the two bodies from the same pinned revision and frame size")
    grip = tuple(motion["source_grip_px"])
    axe = target_samples["axe-west"]
    original_timing = [record["duration_ms"] for record in motion["frames"]]
    if motion["mirror_reference"] or not motion["behind_body"] or [f["duration_ms"] for f in axe["frames"]] != original_timing:
        raise ValueError("Use a west-facing behind-body profile with the same walk timing")
    times = np.cumsum([0, *original_timing])
    track = np.array([(*record["offset_px"], record["angle_degrees"]) for record in motion["frames"]], dtype=float)
    profiles, shifts = compare_body_placement(track, times, rgba(args.target / axe["base"]),
                                               rgba(args.target / axe["equipment"]), axe, size,
                                               reference(args.source, source_samples, "axe", size), grip)
    results = {}
    for side in ("west", "east"):
        mirrored = side == "east"
        layout_sample = target_samples[f"axe-{side}"]
        side_profiles = {key: motion_profile(layout_sample, size, grip, poses * [-1, 1, -1] if mirrored else poses,
                                            mirrored=mirrored) for key, poses in profiles.items()}
        for key, profile in side_profiles.items():
            save_json(args.output / "profiles" / f"{key}-{side}.json", profile)
        for item in ("axe", "hammer", "pickaxe"):
            name = f"{item}-{side}"
            sample = target_samples[name]
            if sample["base"] != layout_sample["base"] or sample["frames"] != layout_sample["frames"]:
                raise ValueError(f"{name} does not share the calibration body and layout")
            base, gear = [rgba(args.target / sample[key]) for key in ("base", "equipment")]
            original_art = reference(args.source, source_samples, item, size)
            local_art = reference(args.target, target_samples, item, size)
            ref_dir = args.output / "references"
            ref_dir.mkdir(parents=True, exist_ok=True)
            original_art.save(ref_dir / f"{item}.png")
            comparison = {key: (profile, original_art) for key, profile in side_profiles.items()}
            comparison["new_body_front_art"] = (side_profiles["reuse"], local_art)
            results[name] = {}
            for key, (profile, art) in comparison.items():
                output = render_equipment_atlas(base, art, profile)
                folder = args.output / "applied" / key / name
                folder.mkdir(parents=True, exist_ok=True)
                output.save(folder / "equipment.png")
                save_json(folder / "layout.json", motion_layout(profile))
                if key == "dense_translation" and name == "axe-west":
                    continue
                raw = [silhouette_iou(frame(output, sample, index, size), frame(gear, sample, index, size))
                       for index in REVIEW_FRAMES]
                results[name][key] = {"frames": len(raw), "iou": mean(raw), "per_frame_iou": raw}

    report = {"source_revision": source["source_revision"], "anchor_frames": ANCHORS, "scored_frames": REVIEW_FRAMES,
              "search_radius_px": SEARCH_RADIUS, "west_shifts_px": shifts,
              "scope": "Fixed angles transferred to the LPC female walk. The east side mirrors west calibration.",
              "results": results}
    save_json(args.output / "summary.json", report)
    shutil.copyfile(args.target / "CREDITS.csv", args.output / "CREDITS.csv")
    print(json.dumps({name: {key: round(row["iou"], 6) for key, row in comparison.items()}
                      for name, comparison in results.items()}, indent=2))


if __name__ == "__main__":
    main()
