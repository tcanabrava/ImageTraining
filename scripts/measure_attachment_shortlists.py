"""Compare matched-budget placement proposals using trained Blender landmarks."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import shutil
from statistics import mean

import numpy as np
from PIL import Image
import torch

from equipment_fitter.data import save_json
from measure_mpfb_equipment_variations import affine_fit, match_key, project_basis, silhouette_iou, visible_target
from measure_placement_proposals import proposals
from mpfb_equipment_learning import PlacementModel, apply_visibility, build_visibility_model
from train_attachment_shortlists import (
    AttachmentHeatmaps, CATEGORIES, CONFIG, OUTPUT, RelativeAxisHeatmaps, body_tile, points,
)
from train_mpfb_equipment_fitting import base_path, image, neutral_reference, read_frames, reference_banks, target_guides
from train_mpfb_weapon_guides import BASELINE, TEST_ROOT, correct_guide


LOCAL_GRID = Path("configs/mana-world-authored-training.json")
CROSS = ((0, 0), (-4, 0), (4, 0), (0, -4), (0, 4))
ANGLES = (-60, -30, -15, 0, 15, 30, 60)


@torch.inference_mode()
def landmarks(model, root, row, neutral, size):
    body, ref = [body_tile(base_path(root, record))[None].float() / 255 for record in (row, neutral)]
    source = torch.tensor(points(neutral["parts"][0], size), dtype=torch.float32)[None]
    code = torch.tensor([CATEGORIES.index(row["category"])])
    heatmaps, predicted = model.inference(body, ref, source, code)
    grip, end = predicted[0].numpy() * size
    locations = model.locations.flatten(1).T.numpy() * size
    scores = heatmaps[0, 0].flatten().numpy()
    centers = [grip]
    for location in locations[np.argsort(-scores, kind="stable")]:
        if all(np.linalg.norm(location - center) >= size * 9 / 160 for center in centers):
            centers.append(location)
        if len(centers) == 4:
            break
    return centers, end - grip


def spec(guide):
    points = np.asarray(guide["origin"][:2])
    return [*points, *guide["axes"][0][:2]]


def perturb(center, axis, dx, dy, angle, step):
    sin, cos = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
    return [*(center + np.array([dx, dy]) * step), *(np.array([[cos, -sin], [sin, cos]]) @ axis)]


def candidate_specs(body, prior, centers, learned_axis, grid, budget):
    step = body.width / 160
    origin = np.asarray(prior["origin"][:2])
    axis = np.asarray(prior["axes"][0][:2])
    def standard(poses):
        return [perturb(origin, axis, dx, dy, angle, step) for dx, dy, angle in poses]

    families = {name: standard(poses) for name, poses in
                proposals(body.resize((160, 160)), origin / step, [0, 0, 0], grid).items()}
    learned = [perturb(center, learned_axis, dx, dy, angle, step)
               for center, (dx, dy), angle in product(centers, CROSS, ANGLES)]
    prior_cross = standard([(dx, dy, angle) for (dx, dy), angle in product(CROSS, ANGLES)])
    unique = dict.fromkeys(map(tuple, [*prior_cross, *learned, *families["local"]]))
    families["learned"] = [list(pose) for pose in list(unique)[:budget]]
    if any(len({tuple(pose) for pose in items}) != budget for items in families.values()):
        raise ValueError("Every proposal family must meet the same distinct candidate budget")
    return families


def guide_for(prior, pose):
    grip, axis = np.asarray(pose).reshape(2, 2)
    return correct_guide(prior, grip, grip + axis)


def cropped_alpha_iou(source, bbox, source_basis, source_origin, guide, target, target_area):
    """Score the native affine warp inside its transformed alpha bounds."""
    basis = project_basis(guide)
    target_origin = guide["origin"][:2]
    matrix = source_basis @ np.linalg.inv(basis)
    ends = np.linalg.solve(matrix, (bbox - source_origin).T).T + target_origin
    lo = np.maximum(0, np.floor(ends.min(axis=0)).astype(int))
    hi = np.minimum(source.size, np.ceil(ends.max(axis=0)).astype(int))
    if np.any(hi <= lo):
        return float(target_area == 0)
    offset = source_origin - matrix @ (target_origin - lo)
    parameters = np.column_stack((matrix, offset)).ravel()
    rendered = source.transform(tuple(hi - lo), Image.Transform.AFFINE, parameters, Image.Resampling.BICUBIC)
    mask = np.asarray(rendered) >= 128
    x0, y0 = lo
    x1, y1 = hi
    intersection = np.count_nonzero(mask & target[y0:y1, x0:x1])
    union = np.count_nonzero(mask) + target_area - intersection
    return float(intersection / union) if union else 1.0


def score_case(root, row, neutral, record, visibility, thresholds, output):
    prior = record["prior"]
    original = neutral["parts"][0]
    reference = image(root / neutral["folder"] / "unoccluded.png")
    source = reference.getchannel("A")
    x0, y0, x1, y1 = source.getbbox()
    bbox = np.array(list(product((x0 - 2, x1 + 2), (y0 - 2, y1 + 2))))
    source_basis = project_basis(original)
    source_origin = np.array(original["origin"][:2])
    folder = root / row["folder"]
    target = image(folder / "unoccluded.png")
    mask = np.asarray(target.getchannel("A")) >= 128
    area = np.count_nonzero(mask)

    def score(pose):
        return cropped_alpha_iou(source, bbox, source_basis, source_origin, guide_for(prior, pose), mask, area)

    prior_pose = spec(prior)
    new_pose = record["learned_top"]
    base_layer, predicted = [affine_fit(reference, original, guide_for(prior, pose))
                             for pose in (prior_pose, new_pose)]
    baseline, direct = [silhouette_iou(layer, target) for layer in (base_layer, predicted)]
    if any(abs(score(pose) - metric) > 1e-8 for pose, metric in ((prior_pose, baseline), (new_pose, direct))):
        raise ValueError(f'Cropped candidate scoring diverges from native rendering at {row["folder"]}')
    best = {method: max(baseline, *(score(pose) for pose in poses))
            for method, poses in record["candidates"].items()}
    exact = row["parts"][0]
    exact_points = points(exact, reference.width) * reference.width
    predicted_grip, predicted_axis = np.asarray(new_pose).reshape(2, 2)
    body = image(base_path(root, row))
    visible = visible_target(target, image(folder / "matte.png"))
    threshold = thresholds[row["category"]]["threshold"]
    visible_base, visible_pred = [apply_visibility(visibility, body, layer, row["category"], torch.device("cpu"), threshold)
                                  for layer in (base_layer, predicted)]
    if (row["body"], row["view"], row["pose"]) == ("lean", "quarter", "cross-body"):
        dest = output / "review" / row["category"]
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base_path(root, row), dest / "base.png")
        for name, art in (("equipment", visible_pred), ("starting-equipment", visible_base), ("target", visible),
                          ("composite", Image.alpha_composite(body, visible_pred))):
            art.save(dest / f"{name}.png")
    return {"body": row["body"], "pose": row["pose"], "category": row["category"], "folder": row["folder"],
            "starting_amodal": baseline, "learned_top_amodal": direct,
            "starting_visible": silhouette_iou(visible_base, visible),
            "learned_top_visible": silhouette_iou(visible_pred, visible),
            "exact_attachment_amodal": score(spec(exact)),
            "grip_error_px": float(np.linalg.norm(predicted_grip - exact_points[0])),
            "endpoint_error_px": float(np.linalg.norm(predicted_grip + predicted_axis - exact_points[1])),
            **{f"best_{family}_amodal": value for family, value in best.items()}}


@torch.inference_mode()
def evaluate(args):
    config = json.loads(args.config.read_text())
    grid = json.loads(LOCAL_GRID.read_text())
    size, scale, rows = read_frames(args.holdout, grouped=False)
    banks = reference_banks(rows)
    target = [row for row in rows if not row["reference"] and row["name"] in config["test_designs"]]
    if {row["name"] for row in target} != set(config["test_designs"]):
        raise ValueError("The complete set of held-out prototypes is required")
    baseline = torch.load(args.baseline, map_location="cpu", weights_only=True)
    placement = PlacementModel().eval()
    placement.load_state_dict(baseline["placement"])
    visibility = build_visibility_model().eval()
    visibility.load_state_dict(baseline["visibility"])
    thresholds = baseline["report"]["visibility"]["thresholds"]
    priors = {}
    for row in target:
        neutral = neutral_reference(banks[match_key(row)])
        priors[row["folder"]], = target_guides(placement, args.holdout, row, neutral, size, scale, torch.device("cpu"))
    if args.seed is not None and args.seed not in config["seeds"]:
        raise ValueError("The evaluation seed must be listed in the configuration")
    for seed in config["seeds"] if args.seed is None else [args.seed]:
        output = args.output / f"seed-{seed}"
        checkpoint = output / "attachment.pt"
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model = (RelativeAxisHeatmaps() if state.get("relative_axis") else AttachmentHeatmaps()).eval()
        model.load_state_dict(state["model"])
        records = {}
        for row in target:
            neutral = neutral_reference(banks[match_key(row)])
            centers, axis = landmarks(model, args.holdout, row, neutral, size)
            prior = priors[row["folder"]]
            body = image(base_path(args.holdout, row))
            records[row["folder"]] = {"prior": prior, "learned_top": np.r_[centers[0], axis].tolist(),
                                      "candidates": candidate_specs(body, prior, centers, axis, grid, config["candidate_budget"])}
        bank = output / "test-candidates.json"
        bank.write_text(json.dumps(records, separators=(",", ":"), allow_nan=False) + "\n")
        comparisons = [score_case(args.holdout, row, neutral_reference(banks[match_key(row)]), records[row["folder"]],
                                  visibility, thresholds, output) for row in target]
        metrics = [key for key, value in comparisons[0].items() if isinstance(value, float)]
        cohorts = {"all": comparisons, **{c: [row for row in comparisons if row["category"] == c] for c in CATEGORIES}}
        means = {group: {"frames": len(cohort), **{key: mean(row[key] for row in cohort) for key in metrics}}
                 for group, cohort in cohorts.items()}
        save_json(output / "comparison.json", {"means": means, "frames": comparisons, "canvas": size,
                  "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
                  "candidate_bank_sha256": sha256(bank.read_bytes()).hexdigest(),
                  "seed": seed, "selected_step": state["step"], "candidate_budget": config["candidate_budget"]})
        print(f"seed {seed} " + json.dumps(means["all"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--holdout", type=Path, default=TEST_ROOT)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, help="Evaluate a single trained seed.")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    evaluate(args)


if __name__ == "__main__":
    main()
