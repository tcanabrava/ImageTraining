"""Probe the Blender-trained fitter on independently authored LPC layers."""

import argparse
import json
from pathlib import Path
import shutil
from statistics import mean

from PIL import Image
import torch

from equipment_fitter.data import frame, rgba, scored_indices
from measure_mpfb_equipment_variations import affine_fit, silhouette_iou
from mpfb_equipment_learning import (
    BODY_SIZE, PlacementModel, apply_visibility, attachment_code, build_visibility_model,
    image_channels, native_guide, scaled_guide,
)
from train_mpfb_weapon_guides import SIZE as WEAPON_SIZE, correct_guide, predict_points, weapon_from_state


ROOT = Path("data/lpc-equipment-placement-holdout")
PILOT = Path("runs/mpfb-equipment-fitting-pilot")
# These source marks were read on the first frame with the item over the body.
# The two planar axes and nominal depth give the model the expected source input.
SOURCES = {
    "axe": ("axe", {"origin": [40, 46, 4.5], "axes": [[-15, 0, 0], [0, 10, 0], [0, 0, 0.045]]}),
    "legion": ("armor", {"origin": [32, 41, 4.5], "axes": [[0, -15, 0], [8, 0, 0], [0, 0, -0.13]]}),
    "plate": ("armor", {"origin": [32, 41, 4.5], "axes": [[0, -15, 0], [9, 0, 0], [0, 0, -0.13]]}),
}
ORTHO_SCALE = 2.85
# The supplied grip mark is on the character's left in the south-facing source.
ATTACHMENT_HAND = "left"


def pose_image(image, resolution=BODY_SIZE):
    downsampled = image.resize((resolution, resolution), Image.Resampling.BILINEAR)
    return torch.from_numpy(image_channels(downsampled)).float().unsqueeze(0) / 255


@torch.no_grad()
def probe(root, output, weights, weapon_weights=None):
    data = json.loads((root / "dataset.json").read_text())
    size = tuple(data["frame_size"])
    placement = PlacementModel()
    visibility = build_visibility_model()
    placement.load_state_dict(weights["placement"])
    visibility.load_state_dict(weights["visibility"])
    placement.eval()
    visibility.eval()
    thresholds = weights["report"]["visibility"]["thresholds"]
    weapon = None
    if weapon_weights:
        weapon = weapon_from_state(weapon_weights, torch.device("cpu"))
    report = {}
    for sample in data["samples"]:
        name = sample["id"]
        category, source_guide = SOURCES[name]
        base = rgba(root / sample["base"])
        targets = rgba(root / sample["equipment"])
        reference_index = sample["reference_frame"]
        clean_reference = pose_image(frame(base, sample, reference_index, size))
        reference = frame(targets, sample, reference_index, size)
        source = scaled_guide(source_guide, size[0], ORTHO_SCALE).unsqueeze(0)
        code = attachment_code(category, 0).unsqueeze(0)
        weapon_source = source[:, :2, :2]
        if weapon is not None and category == "axe":
            weapon_reference = pose_image(frame(base, sample, reference_index, size), WEAPON_SIZE)
            self_grip, self_endpoint = predict_points(weapon, weapon_reference, weapon_reference,
                                                      weapon_source, ATTACHMENT_HAND)
            grip_bias = self_grip - weapon_source[:, 0]
            endpoint_bias = self_endpoint - weapon_source.sum(dim=1)
        results = []
        for index in scored_indices(targets, sample, size):
            body = frame(base, sample, index, size)
            target = frame(targets, sample, index, size)
            prediction = placement(pose_image(body), clean_reference, source, code)[0]
            guide = native_guide(prediction, size[0], ORTHO_SCALE)
            moved = affine_fit(reference, source_guide, guide)
            fitted = apply_visibility(visibility, body, moved, category, torch.device("cpu"),
                                      thresholds[category]["threshold"])
            scores = {"frame": index, "static": silhouette_iou(reference, target),
                      "placement": silhouette_iou(moved, target), "fitted": silhouette_iou(fitted, target)}
            extra_layers = ()
            if weapon is not None and category == "axe":
                grip, endpoint = predict_points(weapon, pose_image(body, WEAPON_SIZE), weapon_reference,
                                                weapon_source, ATTACHMENT_HAND)
                proposed = correct_guide(guide, grip[0].numpy() * size[0], endpoint[0].numpy() * size[0])
                moved_weapon = affine_fit(reference, source_guide, proposed)
                fitted_weapon = apply_visibility(visibility, body, moved_weapon, category, torch.device("cpu"),
                                                 thresholds[category]["threshold"])
                scores["weapon_placement"] = silhouette_iou(moved_weapon, target)
                scores["weapon_fitted"] = silhouette_iou(fitted_weapon, target)
                anchored = correct_guide(guide, (grip - grip_bias)[0].numpy() * size[0],
                                         (endpoint - endpoint_bias)[0].numpy() * size[0])
                moved_anchored = affine_fit(reference, source_guide, anchored)
                fitted_anchored = apply_visibility(visibility, body, moved_anchored, category, torch.device("cpu"),
                                                   thresholds[category]["threshold"])
                scores["anchored_placement"] = silhouette_iou(moved_anchored, target)
                scores["anchored_fitted"] = silhouette_iou(fitted_anchored, target)
                extra_layers = (("weapon-equipment.png", fitted_weapon), ("anchored-equipment.png", fitted_anchored))
            results.append(scores)
            dest = output / name / f"{index:02}"
            dest.mkdir(parents=True, exist_ok=True)
            for filename, image in (("base.png", body), ("equipment.png", fitted), ("target.png", target)) + extra_layers:
                image.save(dest / filename)
        report[name] = {"category": category, "frames": len(results),
                        **{method: round(mean(row[method] for row in results), 6)
                           for method in results[0] if method != "frame"},
                        "results": results}
        if weapon is not None and category == "axe":
            report[name]["attachment_hand"] = ATTACHMENT_HAND
            report[name]["self_grip_error_px"] = round(float(grip_bias.norm()) * size[0], 4)
            report[name]["self_endpoint_error_px"] = round(float(endpoint_bias.norm()) * size[0], 4)
    shutil.copyfile(root / "CREDITS.csv", output / "CREDITS.csv")
    shutil.copyfile(root / "provenance.json", output / "provenance.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--checkpoint", type=Path, default=PILOT / "equipment-fit.pt")
    parser.add_argument("--weapon-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=PILOT / "lpc-probe")
    args = parser.parse_args()
    torch.set_num_threads(3)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    weapon = torch.load(args.weapon_checkpoint, weights_only=True, map_location="cpu") if args.weapon_checkpoint else None
    report = probe(args.dataset, args.output, state, weapon)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: {key: value for key, value in group.items() if key != "results"}
                      for name, group in report.items()}, indent=2))


if __name__ == "__main__":
    main()
