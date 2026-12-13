"""Measure marked-patch tracking on clean bodies using held-out equipment layers."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from equipment_fitter.data import frame, rgba, save_json, scored_indices
from equipment_fitter.lpc import import_lpc
from measure_mpfb_equipment_variations import silhouette_iou


SELECTION = Path("configs/lpc-axe-tracking.json")
PATCH_RADIUS = 4
SEARCH_RADIUS = 9
ORACLE_RADIUS = 16


def premultiplied(image):
    pixels = np.asarray(image, dtype=np.int32)
    alpha = pixels[..., 3:]
    return np.concatenate((pixels[..., :3] * alpha, 255 * alpha), axis=-1)


def mark_shift(source, target, mark, offsets):
    x, y = mark
    height, width = source.shape[:2]
    radius = PATCH_RADIUS
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Grip mark outside the source body canvas: {mark}")
    source = np.pad(source, ((radius, radius), (radius, radius), (0, 0)))
    target = np.pad(target, ((radius, radius), (radius, radius), (0, 0)))
    patch_width = 2 * radius + 1
    template = source[y:y + patch_width, x:x + patch_width]

    def error(offset):
        dx, dy = offset
        left, top = x + dx, y + dy
        patch = target[top:top + patch_width, left:left + patch_width]
        return np.abs(template - patch).sum()

    return min((offset for offset in offsets if 0 <= x + offset[0] < width and 0 <= y + offset[1] < height),
               key=error)


def shifted(layer, offset):
    result = Image.new("RGBA", layer.size)
    result.paste(layer, offset)
    return result


def displacements(radius):
    offsets = [(dx, dy) for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1)]
    return sorted(offsets, key=lambda offset: offset[0] ** 2 + offset[1] ** 2)


def score_view(dataset, sample, size, marks, output, looping):
    bodies = rgba(dataset / sample["base"])
    equipment = rgba(dataset / sample["equipment"])
    frames = [frame(bodies, sample, index, size) for index in range(len(sample["frames"]))]
    pixels = [premultiplied(body) for body in frames]
    first = sample["reference_frame"]
    source = frame(equipment, sample, first, size)
    offsets = displacements(SEARCH_RADIUS)
    oracle_offsets = displacements(ORACLE_RADIUS)
    candidates = [shifted(source, offset) for offset in oracle_offsets]
    references = {index: frame(equipment, sample, index, size) for index in marks}
    if looping and len(marks) > 1:
        loop_boundaries = np.cumsum([0, *(item["duration_ms"] for item in sample["frames"])])
        mark_times = loop_boundaries[list(marks)]
        positions = [np.interp(loop_boundaries[:-1], mark_times, coords, period=loop_boundaries[-1])
                     for coords in zip(*marks.values(), strict=True)]
        loop_positions = np.column_stack(positions)
    rows = []
    for index in scored_indices(equipment, sample, size):
        offset = mark_shift(pixels[first], pixels[index], marks[first], offsets)
        predicted = shifted(source, offset)
        layers = {"equipment.png": predicted}
        assisted = len(marks) > 1 and index not in marks
        if assisted:
            selected = min(marks, key=lambda anchor: np.abs(pixels[anchor] - pixels[index]).sum())
            alternate = mark_shift(pixels[selected], pixels[index], marks[selected], offsets)
            layers["two-reference-equipment.png"] = shifted(references[selected], alternate)
            if looping:
                interpolated = tuple(np.rint(loop_positions[index] - marks[selected]).astype(int).tolist())
                layers["interpolated-equipment.png"] = shifted(references[selected], interpolated)
        target = frame(equipment, sample, index, size)
        oracle_iou, oracle_shift = max(((silhouette_iou(candidate, target), shift)
                                        for candidate, shift in zip(candidates, oracle_offsets, strict=True)),
                                       key=lambda option: option[0])
        row = {"frame": index, "static": silhouette_iou(source, target),
               "tracked": silhouette_iou(predicted, target), "tracked_shift_px": offset,
               "oracle_translation": oracle_iou, "oracle_shift_px": oracle_shift,
               "exact_rgba": bool(np.array_equal(np.asarray(predicted), np.asarray(target)))}
        if assisted:
            row.update(two_reference=silhouette_iou(layers["two-reference-equipment.png"], target),
                       selected_reference=selected, two_reference_shift_px=alternate)
            if looping:
                row.update(two_reference_interpolated=silhouette_iou(layers["interpolated-equipment.png"], target),
                           interpolated_shift_px=interpolated)
        rows.append(row)
        dest = output / f"{index:02}"
        dest.mkdir(parents=True, exist_ok=True)
        for name, layer in {"base.png": frames[index], "target.png": target, **layers}.items():
            layer.save(dest / name)
    if not rows:
        raise ValueError(f"No scoreable frames for {sample['id']}")
    means = {metric: mean(row[metric] for row in rows) for metric in ("static", "tracked", "oracle_translation")}
    paired = [row for row in rows if "two_reference" in row]
    if paired:
        metrics = ["tracked", "two_reference"]
        if looping:
            metrics.append("two_reference_interpolated")
        means["paired"] = {"frames": len(paired), **{metric: mean(row[metric] for row in paired) for metric in metrics}}
    return {"frames": len(rows), "marks": marks, "means": means,
            "exact_rgba_frames": sum(row["exact_rgba"] for row in rows), "scores": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    parser.add_argument("--dataset", type=Path, default=Path("data/lpc-axe-tracking"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache/lpc"))
    parser.add_argument("--output", type=Path, default=Path("runs/lpc-axe-tracking"))
    args = parser.parse_args()
    config = json.loads(args.selection.read_text())
    if not args.dataset.exists():
        import_lpc(args.selection, args.dataset, args.cache)
    selection = json.loads((args.dataset / "selection.json").read_text())
    if selection != config:
        raise ValueError("Tracking configuration differs from the imported dataset selection")
    dataset = json.loads((args.dataset / "dataset.json").read_text())
    marks = {view["name"]: {int(index): point for index, point in view["marks"].items()}
             for view in config["views"]}
    size = tuple(dataset["frame_size"])
    results = {sample["id"]: score_view(args.dataset, sample, size, marks[sample["view"]], args.output / sample["id"],
                                        config.get("looping", False))
               for sample in dataset["samples"]}
    report = {"source_revision": config["revision"], "patch_width_px": 2 * PATCH_RADIUS + 1,
              "search_radius_px": SEARCH_RADIUS, "oracle_radius_px": ORACLE_RADIUS, "views": results}
    save_json(args.output / "summary.json", report)
    print(json.dumps({name: row["means"] for name, row in results.items()}, indent=2))


if __name__ == "__main__":
    main()
