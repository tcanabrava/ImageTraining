"""Compare animated full-item placement with warping authored side layers."""

import argparse
import json
from pathlib import Path
import shutil
from statistics import mean

import numpy as np
from PIL import Image, ImageOps

from equipment_fitter.data import frame, rgba, save_json, scored_indices
from measure_lpc_grip_translation import displacements, premultiplied, shifted
from measure_mpfb_equipment_variations import silhouette_iou


CONFIG = Path("configs/lpc-tool-side-poses.json")
SEARCH_RADIUS = 8
ANGLES = sorted(range(-36, 37, 2), key=abs)


def visible_pixels(layer):
    return np.asarray(layer.getchannel("A")) >= 128


def behind_body(layer, hidden):
    alpha = np.array(layer.getchannel("A"))
    alpha[hidden] = 0
    result = layer.copy()
    result.putalpha(Image.fromarray(alpha))
    return result


def register_pose(sprite, center, hidden, target, approximate_shift, *, radius=SEARCH_RADIUS, angles=ANGLES):
    """Find a rigid pose that reproduces an approved visible layer."""
    x, y = approximate_shift
    shifts = np.array(displacements(radius)) + [x, y]
    target_mask = visible_pixels(target)
    best_iou, best_pose = -1.0, None
    for angle in angles:
        turned = sprite.rotate(angle, Image.Resampling.NEAREST, center=center)
        masks = np.stack([visible_pixels(shifted(turned, tuple(offset))) for offset in shifts]) & ~hidden
        intersections = np.count_nonzero(masks & target_mask, axis=(1, 2))
        unions = np.count_nonzero(masks | target_mask, axis=(1, 2))
        scores = np.divide(intersections, unions, out=np.ones_like(intersections, dtype=float), where=unions != 0)
        winner = int(scores.argmax())
        if scores[winner] > best_iou:
            best_iou = float(scores[winner])
            best_pose = [*shifts[winner].tolist(), angle]
    return best_pose, best_iou


def pose_layer(sprite, center, pose):
    dx, dy, angle = pose
    layer = sprite.rotate(float(angle), Image.Resampling.NEAREST, center=center)
    return shifted(layer, (round(dx), round(dy)))


def axis_warp(sprite, origin, axis, destination, new_axis):
    """Align two points while preserving width perpendicular to the item axis."""
    length = np.linalg.norm(axis)
    new_length = np.linalg.norm(new_axis)
    along, new_along = axis / length, new_axis / new_length
    source_basis = np.column_stack((along, [-along[1], along[0]]))
    target_basis = np.column_stack((new_along, [-new_along[1], new_along[0]]))
    inverse = source_basis @ np.diag((length / new_length, 1)) @ target_basis.T
    transform = np.column_stack((inverse, origin - inverse @ destination)).ravel()
    return sprite.transform(sprite.size, Image.Transform.AFFINE, transform, Image.Resampling.NEAREST)


def loop_interpolate(times, anchors, values):
    return np.column_stack([np.interp(times[:-1], times[anchors], column, period=times[-1])
                            for column in zip(*values, strict=True)])


def eased_positions(times, anchors, positions):
    period = times[-1]
    anchor_times = times[anchors]
    padded_times = np.r_[anchor_times[-1] - period, anchor_times, anchor_times[0] + period]
    padded_positions = np.vstack((positions[-1], positions, positions[0]))
    left = np.searchsorted(padded_times, times[:-1], side="right") - 1
    fraction = (times[:-1] - padded_times[left]) / (padded_times[left + 1] - padded_times[left])
    weight = ((1 - np.cos(np.pi * fraction)) / 2)[:, None]
    return padded_positions[left] * (1 - weight) + padded_positions[left + 1] * weight


def evaluate_view(root, sample, view, sprite, center, size, output, shared_poses):
    frames = sample["frames"]
    times = np.cumsum([0, *(item["duration_ms"] for item in frames)])
    body = rgba(root / sample["base"])
    equipment = rgba(root / sample["equipment"])
    bodies = [frame(body, sample, index, size) for index in range(len(frames))]
    pixels = [premultiplied(layer) for layer in bodies]
    hidden = [visible_pixels(layer) for layer in bodies]
    marks = {int(index): mark for index, mark in view["frames"].items()}
    anchors = sorted(marks)
    references = {index: frame(equipment, sample, index, size) for index in anchors}
    grips = {index: np.array(marks[index]["grip"]) for index in anchors}
    axes = {index: np.array(marks[index]["axis_mark"]) - grips[index] for index in anchors}
    poses, fits = {}, {}
    for index in anchors:
        poses[index], fits[index] = register_pose(sprite, center, hidden[index], references[index], grips[index] - center)
    grip_track = loop_interpolate(times, anchors, [grips[index] for index in anchors])
    axis_track = loop_interpolate(times, anchors, [axes[index] for index in anchors])
    pose_track = loop_interpolate(times, anchors, [poses[index] for index in anchors])
    # A timing mark can reuse a calibrated angle while the grip continues moving.
    angles = {index: poses[index][2] for index in anchors}
    for frame_index, source_index in view["rotation_holds"].items():
        hold = int(frame_index)
        if not 0 <= hold < len(frames) or hold in marks or source_index not in marks:
            raise ValueError(f"Invalid rotation hold: frame {hold} using anchor {source_index}")
        angles[hold] = poses[source_index][2]
    angular_track = np.interp(times[:-1], times[list(angles)], list(angles.values()), period=times[-1])
    timed_track = np.column_stack((pose_track[:, :2], angular_track))
    eased_track = np.column_stack((eased_positions(times, anchors, [poses[index][:2] for index in anchors]), angular_track))
    rows = []
    for index in scored_indices(equipment, sample, size):
        if index in references:
            continue
        selected = min(anchors, key=lambda anchor: np.abs(pixels[anchor] - pixels[index]).sum())
        reference = references[selected]
        grip, axis = grips[selected], axes[selected]
        translation = shifted(reference, tuple(np.rint(grip_track[index] - grip).astype(int).tolist()))
        directed = axis_warp(reference, grip, axis, grip_track[index], axis_track[index])
        full = pose_layer(sprite, center, pose_track[index])
        timed = pose_layer(sprite, center, timed_track[index])
        eased = pose_layer(sprite, center, eased_track[index])
        layers = {"translation": translation, "translation_occluded": behind_body(translation, hidden[index]),
                  "two_marks_occluded": behind_body(directed, hidden[index]), "complete_art_occluded": behind_body(full, hidden[index]),
                  "complete_art_angle_holds": behind_body(timed, hidden[index]),
                  "complete_art_eased_translation": behind_body(eased, hidden[index])}
        if shared_poses is not None:
            shared = pose_layer(sprite, center, shared_poses[index])
            layers["shared_calibration_motion"] = behind_body(shared, hidden[index])
        # This control fits the authored test target. The candidate poses above use approved references and timing marks.
        target = frame(equipment, sample, index, size)
        search_center = np.rint(pose_track[index, :2]).astype(int)
        oracle_pose, oracle_iou = register_pose(sprite, center, hidden[index], target, search_center)
        eased_center = np.rint(eased_track[index, :2]).astype(int)
        _, exact_translation = register_pose(sprite, center, hidden[index], target, eased_center,
                                             angles=(float(eased_track[index, 2]),))
        _, exact_angle = register_pose(sprite, center, hidden[index], target, eased_center, radius=0)
        rows.append({"frame": index, "selected_reference": selected, "predicted_pose": pose_track[index].tolist(),
                     "timed_pose": timed_track[index].tolist(), "eased_pose": eased_track[index].tolist(),
                     "oracle_pose": oracle_pose, "oracle": oracle_iou,
                     "oracle_translation_only": exact_translation, "oracle_angle_only": exact_angle,
                     **{method: silhouette_iou(image, target) for method, image in layers.items()}})
        dest = output / f"{index:02}"
        dest.mkdir(parents=True, exist_ok=True)
        for filename, image in {"base.png": bodies[index], "target.png": target,
                                **{f"{name}-equipment.png": layer for name, layer in layers.items()}}.items():
            image.save(dest / filename)
    metrics = ["translation", "translation_occluded", "two_marks_occluded", "complete_art_occluded",
               "complete_art_angle_holds", "complete_art_eased_translation", "oracle_angle_only",
               "oracle_translation_only", "oracle"]
    if shared_poses is not None:
        metrics.append("shared_calibration_motion")
    return {"anchor_fit_iou": fits, "anchor_poses": poses, "frames": len(rows),
            "means": {key: mean(row[key] for row in rows) for key in metrics},
            "eased_motion": eased_track.tolist(), "scores": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dataset", type=Path, default=Path("data/lpc-rigid-tool-walk"))
    parser.add_argument("--output", type=Path, default=Path("runs/lpc-tool-side-poses"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    manifest = json.loads((args.dataset / "dataset.json").read_text())
    samples = {sample["id"]: sample for sample in manifest["samples"]}
    size = tuple(manifest["frame_size"])
    origin = config["source"]
    calibration = config["calibration_item"]
    suffix = f"-{origin['view']}"
    items = sorted(name.removesuffix(suffix) for name in samples if name.endswith(suffix) and name != calibration + suffix)
    results = {}
    for item in (calibration, *items):
        source = samples[f"{item}{suffix}"]
        sprite = frame(rgba(args.dataset / source["equipment"]), source, origin["frame"], size)
        for side, view in config["views"].items():
            name, calibration_name = f"{item}-{side}", f"{calibration}-{side}"
            sample, calibration_sample = samples[name], samples[calibration_name]
            x, y = origin["grip"]
            art = ImageOps.mirror(sprite) if view["mirror_source"] else sprite
            center = (size[0] - x, y) if view["mirror_source"] else (x, y)
            shared = None
            if item != calibration:
                if sample["base"] != calibration_sample["base"] or sample["frames"] != calibration_sample["frames"]:
                    raise ValueError(f"The {name} transfer requires the same clean body and walk cycle as the calibration")
                shared = results[calibration_name]["eased_motion"]
            results[name] = evaluate_view(args.dataset, sample, view, art, center, size, args.output / name, shared)
    report = {"source_revision": manifest["source_revision"], "allowed_inputs": config,
              "timing_mark_selection": "Rotation holds were chosen after inspecting the target-fit diagnostic.",
              "search_radius_px": SEARCH_RADIUS,
              "rotation_degrees": sorted(ANGLES), "views": results}
    save_json(args.output / "summary.json", report)
    shutil.copyfile(args.dataset / "CREDITS.csv", args.output / "CREDITS.csv")
    print(json.dumps({name: row["means"] for name, row in results.items()}, indent=2))


if __name__ == "__main__":
    main()
