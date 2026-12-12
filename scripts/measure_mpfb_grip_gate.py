"""Calibrate when to accept or skip the learned 2D grip correction."""
import argparse
import json
from itertools import chain
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch

from equipment_fitter.data import rgba, save_json
from measure_mpfb_sword_anchor_density import LAYOUTS, alpha_mask
from measure_mpfb_sword_keyframes import interpolate_cubic
from measure_mpfb_sword_visibility import warp_profile
from train_mpfb_grip_heatmap import (
    GRID, ROOT as HEATMAP_ROOT, disk_noise, evaluation_frames, model_instance, posterior_for, score, summary,
)
from train_mpfb_sword_refiner import TEST_STYLE, export_layers

ROOT = Path("runs/mpfb-grip-gate")
CALIBRATION = Path("runs/mpfb-grip-validation")
TRAJECTORY_CALIBRATION = Path("runs/mpfb-grip-trajectory-calibration")
RADII = (0.5, 1, 2, 4, 8, 12)
THRESHOLDS = (0, 0.1, 0.25, 0.5, 1, 2)
FEATURES = (
    "move_pixels", "heatmap_spread_pixels", "heatmap_peak", "mass_near_prior",
    "prior_signed_outline_distance", "proposal_signed_outline_distance",
)


def signed_distance(alpha, point):
    inside = alpha[np.clip(int(point[1]), 0, alpha.shape[0] - 1),
                   np.clip(int(point[0]), 0, alpha.shape[1] - 1)]
    y, x = np.where(alpha != inside)
    distance = np.hypot(x + 0.5 - point[0], y + 0.5 - point[1])
    return float(distance.min()) * (-1 if inside else 1)


def proposal_features(model, base, prior):
    posterior, origin = posterior_for(model, base, prior)
    local = (GRID * posterior).sum(dim=(1, 2))
    proposal = origin + local.numpy()
    spread = ((GRID - local[:, None, None]).square().sum(dim=0) * posterior).sum().sqrt()
    prior_local = torch.tensor(prior - origin, dtype=torch.float32)
    near_prior = (GRID - prior_local[:, None, None]).square().sum(dim=0) <= 1.5**2
    alpha = alpha_mask(base)
    features = np.array([
        np.linalg.norm(proposal - prior), float(spread), float(posterior.max()), float(posterior[near_prior].sum()),
        signed_distance(alpha, prior), signed_distance(alpha, proposal),
    ])
    return proposal, features


def calibration_examples(model):
    metadata = json.loads((CALIBRATION / "labels.json").read_text())
    rng = np.random.default_rng(613)
    groups = {}
    for entry in metadata["frames"]:
        path = Path(entry["image"])
        base = rgba(CALIBRATION / path)
        truth = np.array(entry["grip"]) * np.array(base.size)
        rows = groups.setdefault(path.parts[0], [])
        for radius in RADII:
            prior = truth + disk_noise(rng, radius)
            corrected, features = proposal_features(model, base, prior)
            start = float(np.linalg.norm(prior - truth))
            end = float(np.linalg.norm(corrected - truth))
            rows.append((features, start, end))
    return groups


def trajectory_examples(model):
    metadata = json.loads((TRAJECTORY_CALIBRATION / "labels.json").read_text())
    clips = {}
    for entry in metadata["frames"]:
        path = Path(entry["image"])
        clip = clips.setdefault((path.parts[0], entry["clip"]), {})
        base = rgba(TRAJECTORY_CALIBRATION / path)
        clip[entry["frame"]] = (entry["time"], np.array(entry["grip"]) * base.size, base)
    all_marks = set(chain.from_iterable(LAYOUTS.values()))
    groups = {}
    rng = np.random.default_rng(7053)
    for (body, _), clip in clips.items():
        rows = groups.setdefault(body, [])
        eligible = [name for name in clip if name not in all_marks]
        for _ in range(5):
            offsets = {name: disk_noise(rng, 1.0) for name in sorted(all_marks)}
            for layout in ("four_marks", "six_marks_near_crossing"):
                points = sorted(LAYOUTS[layout], key=lambda name: clip[name][0])
                times = np.array([clip[name][0] for name in points])
                positions = np.array([clip[name][1] + offsets[name] for name in points])
                for name in eligible:
                    time, truth, base = clip[name]
                    prior = interpolate_cubic(time, times, positions)
                    corrected, features = proposal_features(model, base, prior)
                    rows.append((features, float(np.linalg.norm(prior - truth)),
                                 float(np.linalg.norm(corrected - truth))))
    return groups


def utility(start, end):
    gain = np.clip(start - end, -3, 3)
    # Charge an additional cost for disturbing a grip that starts within one pixel.
    return np.where((start < 1) & (gain < 0), 2 * gain, gain)


def fitted_gate(fit_rows, tuning_rows):
    inputs = np.stack([row[0] for row in fit_rows])
    target = utility(np.array([row[1] for row in fit_rows]), np.array([row[2] for row in fit_rows]))
    center, scale = inputs.mean(axis=0), inputs.std(axis=0).clip(1e-6)
    design = (inputs - center) / scale
    penalty = len(inputs) * 0.1
    coefficients = np.linalg.solve(design.T @ design + penalty * np.eye(len(FEATURES)),
                                   design.T @ (target - target.mean()))
    reference = {"feature_order": FEATURES, "center": center.tolist(), "scale": scale.tolist(),
                 "coefficients": coefficients.tolist(), "intercept": float(target.mean())}
    tuning_inputs = np.stack([row[0] for row in tuning_rows])
    start = np.array([row[1] for row in tuning_rows])
    end = np.array([row[2] for row in tuning_rows])
    gains = utility(start, end)
    decisions = predicted_utility(reference, tuning_inputs)
    candidates = []
    for threshold in THRESHOLDS:
        apply = decisions > threshold
        candidates.append({"threshold": threshold, "mean_utility": float(np.where(apply, gains, 0).mean()),
                           "acceptance": float(apply.mean())})
    candidates.append({"threshold": None, "mean_utility": 0.0, "acceptance": 0.0})
    chosen = max(candidates, key=lambda row: (row["mean_utility"], -row["acceptance"]))
    return {**reference, "threshold": chosen["threshold"]}, candidates


def predicted_utility(gate, features):
    return ((features - gate["center"]) / gate["scale"]) @ gate["coefficients"] + gate["intercept"]


def evaluate(model, gate, output):
    rows = []
    review = output / "review"
    bundle = output / "layer-review.zip"
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for motion, layout, name, folder, reference, source, truth, prior in evaluation_frames():
            base_path, target_path = folder / "base.png", folder / f"{TEST_STYLE}.png"
            base, target = rgba(base_path), alpha_mask(rgba(target_path))
            proposal, features = proposal_features(model, base, prior)
            confidence = float(predicted_utility(gate, features))
            apply_gate = gate["threshold"] is not None and confidence > gate["threshold"]
            outline_rule = features[4] > 1 and features[5] < features[4] - 1
            grips = {"interpolation": prior, "heatmap": proposal, "gated": proposal if apply_gate else prior,
                     "outline_gate": proposal if outline_rule else prior}
            layers = {key: warp_profile(reference, source, truth, point) for key, point in grips.items()}
            scores = {key: score(layers[key], target, point, truth["grip"]) for key, point in grips.items()}
            rows.append({"motion": motion, "layout": layout, "frame": name, "utility_prediction": confidence,
                         "gate_applied": apply_gate, "outline_gate_applied": bool(outline_rule), "scores": scores})
            export_layers(review / motion / layout / name, archive, base_path, target_path, base, {
                "interpolation.png": layers["interpolation"], "heatmap.png": layers["heatmap"],
                "equipment.png": layers["gated"], "outline-gate.png": layers["outline_gate"],
            }, review_root=review)
    with ZipFile(bundle) as archive:
        assert archive.testzip() is None
    return rows


def preview(rows, output):
    changed = [row for row in rows if row["gate_applied"]]
    kept = [row for row in rows if not row["gate_applied"]]
    selected = changed[:2] + kept[:3 - min(len(changed), 2)]
    titles = ("Clean base", "Keyframe interpolation", "Always correct", "Confidence gate", "Blender target")
    canvas = Image.new("RGB", (192 * len(titles), 24 + 192 * len(selected)), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(titles):
        draw.text((col * 192 + 8, 8), title, fill="#233444")
    for slot, row in enumerate(selected):
        folder = output / "review" / row["motion"] / row["layout"] / row["frame"]
        base = rgba(folder / "base.png")
        paths = ("interpolation.png", "heatmap.png", "equipment.png", "target.png")
        images = [base, *(Image.alpha_composite(base, rgba(folder / name)) for name in paths)]
        for col, image in enumerate(images):
            tile = image.resize((192, 192), Image.Resampling.NEAREST)
            canvas.paste(tile, (col * 192, 24 + slot * 192), tile)
        draw.text((8, 28 + slot * 192), row["motion"], fill="#233444")
    canvas.save(output / "preview.png")


def decision_summary(rows):
    results = {}
    for method, flag in (("gated", "gate_applied"), ("outline_gate", "outline_gate_applied")):
        changes = [row["scores"][method]["mask_iou"] - row["scores"]["interpolation"]["mask_iou"]
                   for row in rows if row[flag]]
        results[method] = {"accepted": len(changes),
                           "improved": sum(bool(change > 0) for change in changes),
                           "worsened": sum(bool(change < 0) for change in changes)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", action="store_true", help="Calibrate on interpolated motion errors.")
    args = parser.parse_args()
    output = ROOT.with_name("mpfb-grip-trajectory-gate") if args.trajectories else ROOT
    output.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    model = model_instance().eval()
    checkpoint = torch.load(HEATMAP_ROOT / "grip-heatmap.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    groups = trajectory_examples(model) if args.trajectories else calibration_examples(model)
    gate, tuning = fitted_gate(groups["tall-light"], groups["short-heavy"])
    rows = evaluate(model, gate, output)
    report = {
        "scope": "A frozen grip heatmap. A gate is fitted on one newly rendered body and its threshold is chosen on another. It is evaluated on the same three swing motions as the ungated comparison.",
        "decision": "A ridge regression estimates clipped grip-error reduction from heatmap and silhouette features. Moving a grip already within one pixel carries twice the penalty for worsening it. The threshold maximizes this utility on a separate calibration body.",
        "outline_rule": "Apply the proposed move if the prior is over one pixel outside the body and the proposal is at least one pixel closer to the body.",
        "calibration_examples": {name: len(items) for name, items in groups.items()},
        "calibration_errors": (
            "Cubic grip interpolation on six separate clips, using four or six rig-derived keyframe marks "
            "perturbed by up to one pixel. Five trials per clip."
            if args.trajectories else "Independent simulated grip offsets applied to clean calibration frames."
        ),
        "tuning": tuning,
        "learned_gate": gate,
        "applied": {key: sum(row[key] for row in rows) for key in ("gate_applied", "outline_gate_applied")},
        "decisions": decision_summary(rows),
        "target_informed_choice_max_iou": mean(max(row["scores"][name]["mask_iou"]
                                                   for name in ("interpolation", "heatmap")) for row in rows),
        "overall": summary(rows),
        "by_layout": {layout: summary([row for row in rows if row["layout"] == layout])
                      for layout in ("four_marks", "six_marks_near_crossing")},
        "samples": rows,
    }
    preview(rows, output)
    save_json(output / "comparison.json", report)
    print(json.dumps({key: report[key] for key in ("applied", "overall", "by_layout")}, indent=2))
    print("Selected threshold:", gate["threshold"])


if __name__ == "__main__":
    main()
