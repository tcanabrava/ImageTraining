"""Measure reference endpoint detection and destination mark reuse on LPC swings."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from equipment_fitter.data import rgba, save_json
from equipment_fitter.rigid_motion import fit_motion_marks, render_equipment_atlas
from measure_lpc_swing_marks import MARKS
from measure_lpc_tool_swing import CONFIG, score_atlas, tile


def shaft_endpoints(artwork):
    """Estimate the butt and head-side endpoint of a wooden LPC shaft."""
    red, green, blue, alpha = np.moveaxis(np.asarray(artwork, dtype=float), -1, 0)
    visible = alpha >= 128
    shaft = visible & (red > 1.3 * blue) & (red > 65) & (green < 0.85 * red)
    wood = np.argwhere(shaft)[:, ::-1] + 0.5
    other = np.argwhere(visible & ~shaft)[:, ::-1] + 0.5
    if len(wood) < 2:
        raise ValueError("The reference has too few shaft-colored pixels")
    center = wood.mean(axis=0)
    _, _, directions = np.linalg.svd(wood - center, full_matrices=False)
    axis = directions[0]
    projections = (wood - center) @ axis
    ends = center + np.outer([projections.min(), projections.max()], axis)
    radius = min(10, np.ptp(projections) / 3)
    head_votes = [int((np.linalg.norm(other - point, axis=1) < radius).sum()) for point in ends]
    if head_votes[0] == head_votes[1]:
        raise ValueError("Cannot distinguish the head side of the shaft")
    return (ends[::-1] if head_votes[0] > head_votes[1] else ends).tolist()


def interpolate_marks(cels, scored, anchors, suggestions):
    positions = [cels.index(cel) for cel in anchors]
    coordinates = np.asarray([suggestions[f"cel-{cel}"] for cel in anchors]).reshape(-1, 4)
    return {
        str(cel): np.asarray([np.interp(cels.index(cel), positions, values)
                              for values in coordinates.T]).reshape(2, 2).tolist()
        for cel in scored
    }


def render_fits(base, reference, motion, artwork, cels, source_marks, target_marks):
    frames = []
    for cel, record in zip(cels, motion["frames"], strict=True):
        if str(cel) in target_marks:
            fit = fit_motion_marks(motion, record, source_marks[record["pose_reference"]],
                                   target_marks[str(cel)], match_length=True)
            record = {**record, **fit}
        frames.append(record)
    return render_equipment_atlas(base, reference, {**motion, "frames": frames}, artwork)


def evaluate(input_dir, config, marks, view, tool):
    folder = input_dir / f"{tool}-{view}"
    base, reference = (rgba(folder / f"{name}.png") for name in ("base", "reference"))
    motion = json.loads((folder / "nearest-approved-motion.json").read_text())
    artwork = {slot: rgba(folder / "poses" / f"{slot}.png") for slot in motion["pose_references"]}
    cels = config["tools"][tool]["cels"]
    anchors = config["tools"][tool]["references"]
    scored, size = config["score_cels"], config["frame_size"]
    suggestions = {slot: shaft_endpoints(image) for slot, image in artwork.items()}
    interpolated = interpolate_marks(cels, scored, anchors, suggestions)

    manual = marks[view][tool]
    variants = {
        "nearest_reference": ({}, {}),
        "both_manual": (manual["reference"], manual["target"]),
        "automatic_reference": (suggestions, manual["target"]),
        "automatic_reference_and_interpolation": (suggestions, interpolated),
    }
    if tool != "axe":
        axe_base = rgba(input_dir / f"axe-{view}" / "base.png")
        axe_cels = config["tools"]["axe"]["cels"]
        for cel in scored:
            tool_body = tile(base, cels.index(cel), 0, size)
            axe_body = tile(axe_base, axe_cels.index(cel), 0, size)
            if tool_body.tobytes() != axe_body.tobytes():
                raise ValueError(f"{view} {tool} cel {cel} does not share the axe body image")
        variants["axe_destination"] = (manual["reference"], marks[view]["axe"]["target"])

    rendered = {label: render_fits(base, reference, motion, artwork, cels, *points)
                for label, points in variants.items()}
    target = rgba(folder / "target.png")
    truth = {cel: {"visible": tile(target, cels.index(cel), 0, size)} for cel in scored}
    scores = {label: score_atlas(atlas, truth, cels, scored, size) for label, atlas in rendered.items()}
    errors = {slot: np.linalg.norm(np.asarray(suggestions[slot]) - points, axis=1).tolist()
              for slot, points in manual["reference"].items()}
    return {"reference_suggestions": suggestions, "reference_point_errors_px": errors,
            "interpolated_destination": interpolated, "iou": scores}


def average_iou(rows):
    values = {}
    for row in rows:
        for label, scores in row["iou"].items():
            values.setdefault(label, []).extend(scores.values())
    return {label: mean(scores) for label, scores in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--marks", type=Path, default=MARKS)
    parser.add_argument("--input", type=Path, default=Path("runs/lpc-tool-swing"))
    parser.add_argument("--output", type=Path, default=Path("runs/lpc-swing-mark-assistance/summary.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    marks = json.loads(args.marks.read_text())
    results = {view: {tool: evaluate(args.input, config, marks, view, tool) for tool in config["tools"]}
               for view in config["views"]}
    rows = [row for tools in results.values() for row in tools.values()]
    transfer_rows = [row for row in rows if "axe_destination" in row["iou"]]
    errors = [distance for row in rows for pair in row["reference_point_errors_px"].values() for distance in pair]
    overall = average_iou(rows)
    del overall["axe_destination"]
    summary = {
        "source_revision": config["revision"], "scored_source_cels": config["score_cels"],
        "method": {
            "nearest_reference": "Starting pose bank interpolation with no two-point correction.",
            "both_manual": "Same-tool hand-read reference and held-out destination points. Target-guided control.",
            "automatic_reference": "Reference points inferred from LPC palette and shaft geometry. Destination points from the same-tool target-guided control.",
            "automatic_reference_and_interpolation": "Automatic reference points. Destination points linearly interpolated from detected endpoints in approved same-tool cels, using first occurrence in the timeline.",
            "axe_destination": "Same-tool hand-read reference points. Destination points from a separately marked axe at identical clean body pixels and cel index. Hammer and pickaxe only.",
            "layer_order": "Each method retains the starting profile's pre-specified per-cel layer order.",
        },
        "reference_error_px": {"points": len(errors), "median": median(errors), "maximum": max(errors)},
        "mean_iou": overall,
        "mean_iou_hammer_and_pickaxe": average_iou(transfer_rows),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, summary)
    print(json.dumps({key: summary[key] for key in ("reference_error_px", "mean_iou", "mean_iou_hammer_and_pickaxe")}, indent=2))


if __name__ == "__main__":
    main()
