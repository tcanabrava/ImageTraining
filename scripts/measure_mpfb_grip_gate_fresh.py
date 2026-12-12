"""Evaluate frozen confidence gates on two new sword motions."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch

from equipment_fitter.data import rgba, save_json
from measure_mpfb_grip_gate import predicted_utility, proposal_features
from measure_mpfb_sword_anchor_density import alpha_mask
from measure_mpfb_sword_visibility import landmarks, warp_profile
from train_mpfb_grip_heatmap import ROOT as HEATMAP_ROOT
from train_mpfb_grip_heatmap import evaluation_frames, model_instance, score, summary
from train_mpfb_sword_refiner import TEST_STYLE, export_layers

ROOT = Path("runs/mpfb-grip-gate-fresh")
MANUAL_MARKS = Path("configs/mpfb-sword-fresh-grip-marks.json")
MOTIONS = ("diagonal", "return-cut")
GATES = {
    "offset_gate": Path("docs/benchmarks/mpfb-grip-gate.json"),
    "trajectory_gate": Path("docs/benchmarks/mpfb-grip-trajectory-gate.json"),
}


def gate_allows(gate, features):
    threshold = gate["threshold"]
    return threshold is not None and float(predicted_utility(gate, features)) > threshold


def evaluate(model, gates, output, manual_marks):
    review = output / "review"
    bundle = output / "layer-review.zip"
    rows = []
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        if manual_marks is not None:
            archive.write(MANUAL_MARKS, "manual-marks.json")
        for motion, layout, frame, directory, reference, source, truth, prior in evaluation_frames(MOTIONS, manual_marks):
            base_path, target_path = directory / "base.png", directory / f"{TEST_STYLE}.png"
            base, target = rgba(base_path), alpha_mask(rgba(target_path))
            corrected, features = proposal_features(model, base, prior)
            accepts = {name: gate_allows(gate, features) for name, gate in gates.items()}
            accepts["outline_gate"] = bool(features[4] > 1 and features[5] < features[4] - 1)
            grips = {"interpolation": prior, "heatmap": corrected, "exact_grip": truth["grip"]}
            grips.update({name: corrected if apply else prior for name, apply in accepts.items()})
            layers = {name: warp_profile(reference, source, truth, grip) for name, grip in grips.items()}
            scores = {name: score(layers[name], target, grip, truth["grip"]) for name, grip in grips.items()}
            rows.append({"motion": motion, "layout": layout, "frame": frame, "accepted": accepts, "scores": scores})
            export_layers(review / motion / layout / frame, archive, base_path, target_path, base, {
                "interpolation.png": layers["interpolation"], "heatmap.png": layers["heatmap"],
                "offset-gate.png": layers["offset_gate"], "equipment.png": layers["trajectory_gate"],
                "outline-gate.png": layers["outline_gate"], "exact-grip.png": layers["exact_grip"],
            }, review_root=review)
    with ZipFile(bundle) as archive:
        assert archive.testzip() is None
    return rows


def preview(output):
    titles = ("Clean base", "Keyframe interpolation", "Motion-calibrated gate", "Blender target")
    canvas = Image.new("RGB", (192 * len(titles), 24 + 192 * len(MOTIONS)), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(titles):
        draw.text((col * 192 + 8, 8), title, fill="#233444")
    for row, motion in enumerate(MOTIONS):
        folder = output / "review" / motion / "six_marks_near_crossing" / "start-to-mid-2"
        base = rgba(folder / "base.png")
        paths = ("interpolation.png", "equipment.png", "target.png")
        images = [base, *(Image.alpha_composite(base, rgba(folder / name)) for name in paths)]
        for col, image in enumerate(images):
            tile = image.resize((192, 192), Image.Resampling.NEAREST)
            canvas.paste(tile, (col * 192, 24 + row * 192), tile)
        draw.text((8, 28 + row * 192), motion, fill="#233444")
    canvas.save(output / "preview.png")


def decision_counts(rows, method):
    changes = [row["scores"][method]["mask_iou"] - row["scores"]["interpolation"]["mask_iou"]
               for row in rows if row["accepted"][method]]
    return {"accepted": len(changes),
            "improved": sum(bool(change > 0) for change in changes),
            "worsened": sum(bool(change < 0) for change in changes)}


def annotation_errors(manual_marks):
    results = {}
    for motion, marks in manual_marks.items():
        root = Path(f"runs/mpfb-sword-{motion}-inbetweens-3/renders")
        results[motion] = {}
        for name, point in marks.items():
            folder = root / name
            with Image.open(folder / "base.png") as base:
                truth = landmarks(folder, base.size)["grip"]
            results[motion][name] = float(np.linalg.norm(np.array(point) - truth))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual-marks", action="store_true", help="Use visual annotations on the clean keyframes.")
    args = parser.parse_args()
    manual_marks = json.loads(MANUAL_MARKS.read_text()) if args.manual_marks else None
    output = ROOT.with_name("mpfb-grip-gate-manual") if args.manual_marks else ROOT
    output.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    model = model_instance().eval()
    checkpoint = HEATMAP_ROOT / "grip-heatmap.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    gates = {name: json.loads(path.read_text())["learned_gate"] for name, path in GATES.items()}
    rows = evaluate(model, gates, output, manual_marks)
    report = {
        "scope": "Two fresh swing motions, each on a new body and camera. Each motion contributes 13 unmarked frames under each of two grip-mark layouts. Exact blade guides are shared.",
        "inputs": "The heatmap and both learned confidence gates are frozen from earlier experiments. Their thresholds were set without the new motion clips.",
        "grip_marks": (
            "Marked by eye on enlarged clean keyframes before reading their exact grip coordinates in this experiment."
            if args.manual_marks else "Simulated by perturbing Blender keyframe grips by up to one pixel."
        ),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "gate_files": {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                       for name, path in GATES.items()},
        "decisions": {method: decision_counts(rows, method) for method in rows[0]["accepted"]},
        "target_informed_choice_max_iou": mean(max(row["scores"][name]["mask_iou"]
                                                   for name in ("interpolation", "heatmap")) for row in rows),
        "overall": summary(rows),
        "by_layout": {layout: summary([row for row in rows if row["layout"] == layout])
                      for layout in ("four_marks", "six_marks_near_crossing")},
        "by_motion": {motion: summary([row for row in rows if row["motion"] == motion]) for motion in MOTIONS},
        "samples": rows,
    }
    if manual_marks is not None:
        report["annotation_error_pixels"] = annotation_errors(manual_marks)
    preview(output)
    save_json(output / "comparison.json", report)
    print(json.dumps({key: report[key] for key in ("decisions", "overall", "by_motion")}, indent=2))


if __name__ == "__main__":
    main()
