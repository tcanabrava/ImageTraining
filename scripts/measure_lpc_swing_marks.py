"""Evaluate authored grip and tip marks without fitting to the target silhouette."""

import argparse
import json
from pathlib import Path
from statistics import mean

from equipment_fitter.data import rgba, save_json
from equipment_fitter.rigid_motion import fit_motion_marks, motion_layout, render_equipment_atlas
from measure_lpc_tool_swing import CONFIG, score_atlas, tile


MARKS = Path("configs/lpc-rigid-tool-swing-marks.json")
DIAGNOSTIC = Path("docs/benchmarks/lpc-swing-pose-corrections.json")


def evaluate(root, output, config, marks, name, view):
    folder = root / f"{name}-{view}"
    base, target, reference = (rgba(folder / f"{asset}.png") for asset in ("base", "target", "reference"))
    original = json.loads((folder / "nearest-approved-motion.json").read_text())
    artwork = {slot: rgba(folder / "poses" / f"{slot}.png") for slot in original["pose_references"]}
    cels = config["tools"][name]["cels"]
    scored = config["score_cels"]
    size = config["frame_size"]
    rigid, axial = {}, {}
    for cel in scored:
        record = original["frames"][cels.index(cel)]
        source = marks["reference"][record["pose_reference"]]
        desired = marks["target"][str(cel)]
        rigid[cel] = fit_motion_marks(original, record, source, desired)
        axial[cel] = fit_motion_marks(original, record, source, desired, match_length=True)
    affine_rigid = {cel: {**fit, "axis_scale": 1, "axis_degrees": 0} for cel, fit in rigid.items()}
    ground_truth = {cel: {"visible": tile(target, cels.index(cel), 0, size)} for cel in scored}
    output.mkdir(parents=True, exist_ok=True)
    scores = {}
    variants = {"baseline": {}, "two_marks": rigid, "two_marks_affine_rigid": affine_rigid, "two_marks_with_length": axial}
    for label, edits in variants.items():
        profile = {**original, "frames": [{**record, **edits.get(cel, {})}
                                          for cel, record in zip(cels, original["frames"], strict=True)]}
        rendered = render_equipment_atlas(base, reference, profile, artwork)
        scores[label] = score_atlas(rendered, ground_truth, cels, scored, size)
        if label in ("two_marks", "two_marks_with_length"):
            rendered.save(output / f"{label}-equipment.png")
            save_json(output / f"{label}-motion.json", profile)
    save_json(output / "layout.json", motion_layout(original))
    return {"scores": scores, "placement": {"rigid": rigid, "with_length": axial}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--marks", type=Path, default=MARKS)
    parser.add_argument("--input", type=Path, default=Path("runs/lpc-tool-swing"))
    parser.add_argument("--output", type=Path, default=Path("runs/lpc-swing-marks"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    marks = json.loads(args.marks.read_text())
    diagnostic = json.loads(DIAGNOSTIC.read_text())
    results = {view: {name: evaluate(args.input, args.output / f"{name}-{view}", config, marks[view][name], name, view)
                      for name in config["tools"]} for view in config["views"]}
    for view, tools in results.items():
        for name, row in tools.items():
            row["mean_iou"] = {key: mean(values.values()) for key, values in row["scores"].items()}
            control = diagnostic["results"][view][name]["mean_iou"]
            if abs(control["baseline"] - row["mean_iou"]["baseline"]) > 1e-8:
                raise ValueError(f"The starting fit disagrees with the correction benchmark for {name} {view}")
            row["mean_iou"]["target_mask_search"] = control["rotation_and_position"]
    labels = ("baseline", "two_marks", "two_marks_affine_rigid", "two_marks_with_length", "target_mask_search")
    aggregate = {method: mean(result["mean_iou"][method] for tools in results.values() for result in tools.values())
                 for method in labels}
    save_json(args.output / "summary.json", {"source_revision": config["revision"], "scored_source_cels": config["score_cels"],
                                            "marking_protocol": marks["method"], "mean_iou": aggregate, "results": results})
    print(json.dumps({"overall": aggregate, **{view: {tool: row["mean_iou"] for tool, row in values.items()}
                                               for view, values in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
