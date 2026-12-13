"""Measure angle and position corrections with the swing artwork and depth held fixed."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from equipment_fitter.data import rgba, save_json
from equipment_fitter.rigid_motion import render_equipment_atlas, visible_pixels
from measure_lpc_tool_swing import CONFIG, score_atlas, tile, translation_scores


SHIFT_RADIUS = 12
TURN_RADIUS = 90
METHODS = ("baseline", "rotation_only", "position_only", "rotation_and_position")


def corrections(art, grip, metadata, record, body, target):
    pivot = metadata["grip_px"]
    dx, dy = record["offset_px"]
    offset = np.array([round(dx + grip[0] - pivot[0]), round(dy + grip[1] - pivot[1])])
    steps = np.arange(-SHIFT_RADIUS, SHIFT_RADIUS + 1)
    valid = ~visible_pixels(body) if record["behind_body"] else np.ones((body.height, body.width), dtype=bool)
    score = translation_scores(target, valid, offset[0] + steps, offset[1] + steps)
    changes = {method: (-1, 0, 0, 0) for method in METHODS}

    for delta in sorted(range(-TURN_RADIUS, TURN_RADIUS + 1), key=abs):
        angle = record["angle_degrees"] + delta - metadata["angle_degrees"]
        scores = score(art.rotate(angle, Image.Resampling.NEAREST, center=pivot))
        fixed_grip = float(scores[SHIFT_RADIUS, SHIFT_RADIUS])
        # Nearer shifts win ties when the rendered silhouettes overlap equally.
        peaks = np.argwhere(scores == scores.max()) - SHIFT_RADIUS
        y, x = peaks[np.square(peaks).sum(axis=1).argmin()].tolist()
        both = (float(scores.max()), x, y, delta)
        if delta == 0:
            changes["baseline"] = (fixed_grip, 0, 0, 0)
            changes["position_only"] = both
        if fixed_grip > changes["rotation_only"][0]:
            changes["rotation_only"] = (fixed_grip, 0, 0, delta)
        if both[0] > changes["rotation_and_position"][0]:
            changes["rotation_and_position"] = both

    results = {}
    for method, (iou, x, y, delta) in changes.items():
        # Recover profile offsets from the integer pasted origins. A half-pixel
        # input can round differently after an odd integer nudge.
        position = record["offset_px"] if method in ("baseline", "rotation_only") else [
            float(value) for value in (offset + [x, y] - np.array(grip) + pivot)
        ]
        results[method] = {"iou": iou, "offset_px": position, "angle_degrees": record["angle_degrees"] + delta,
                           "offset_change_px": [after - before for after, before in zip(position, record["offset_px"])],
                           "rotation_change_degrees": delta}
    return results


def evaluate(root, output, config, name, view):
    folder = root / f"{name}-{view}"
    base, target, reference = (rgba(folder / f"{asset}.png") for asset in ("base", "target", "reference"))
    original = json.loads((folder / "nearest-approved-motion.json").read_text())
    artwork = {slot: rgba(folder / "poses" / f"{slot}.png") for slot in original["pose_references"]}
    cels = config["tools"][name]["cels"]
    scores = config["score_cels"]
    size = config["frame_size"]
    ground_truth = {cel: {"visible": tile(target, cels.index(cel), 0, size)} for cel in scores}
    edits = {}
    for cel in scores:
        index = cels.index(cel)
        record = original["frames"][index]
        slot = record["pose_reference"]
        edits[cel] = corrections(artwork[slot], original["source_grip_px"], original["pose_references"][slot],
                                 record, tile(base, index, 0, size), ground_truth[cel]["visible"])

    output.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        frames = []
        for cel, record in zip(cels, original["frames"], strict=True):
            if cel in edits:
                edit = edits[cel][method]
                record = {**record, "offset_px": edit["offset_px"], "angle_degrees": edit["angle_degrees"]}
            frames.append(record)
        profile = {**original, "frames": frames}
        rendered = render_equipment_atlas(base, reference, profile, artwork)
        for cel, iou in score_atlas(rendered, ground_truth, cels, scores, size).items():
            if not np.isclose(iou, edits[cel][method]["iou"]):
                raise ValueError(f"Translation search differs from the exported pixels for {name} {view} cel {cel}")
        rendered.save(output / f"{method}-equipment.png")
        save_json(output / f"{method}-motion.json", profile)
    return {"mean_iou": {method: mean(edit[method]["iou"] for edit in edits.values()) for method in METHODS},
            "cels": edits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--input", type=Path, default=Path("runs/lpc-tool-swing"))
    parser.add_argument("--output", type=Path, default=Path("runs/lpc-swing-pose-corrections"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    results = {view: {name: evaluate(args.input, args.output / f"{name}-{view}", config, name, view)
                      for name in config["tools"]} for view in config["views"]}
    report = {"source_revision": config["revision"], "scored_source_cels": config["score_cels"],
              "position_radius_px": SHIFT_RADIUS, "rotation_radius_degrees": TURN_RADIUS,
              "scope": "Target-guided correction of the nearest approved reference profile. Artwork selection and layer order are fixed.",
              "results": results}
    save_json(args.output / "summary.json", report)
    print(json.dumps({view: {name: row["mean_iou"] for name, row in items.items()} for view, items in results.items()}, indent=2))


if __name__ == "__main__":
    main()
