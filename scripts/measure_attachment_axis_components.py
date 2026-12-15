"""Select an attachment axis from paired direction and length predictions."""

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
from measure_attachment_shortlists import guide_for, landmarks
from measure_mpfb_equipment_variations import affine_fit, match_key, silhouette_iou, visible_target
from mpfb_equipment_learning import PlacementModel, apply_visibility, build_visibility_model
from train_attachment_shortlists import AttachmentHeatmaps, CATEGORIES, CONFIG, OUTPUT, RelativeAxisHeatmaps, TRAIN
from train_mpfb_equipment_fitting import base_path, image, neutral_reference, read_frames, reference_banks, target_guides
from train_mpfb_weapon_guides import BASELINE, TEST_ROOT


DEVICE = torch.device("cpu")
RELATIVE = Path("runs/blender-attachment-relative-axis")
RESULTS = Path("runs/blender-attachment-axis-components")
COMBINATIONS = ("heatmap_heatmap", "relative_relative", "heatmap_relative", "relative_heatmap")


def combine(direction, length, fallback):
    magnitude = np.linalg.norm(direction)
    if magnitude <= 1e-8:
        direction = fallback
        magnitude = np.linalg.norm(direction)
    if magnitude <= 1e-8:
        return length
    return direction * (np.linalg.norm(length) / magnitude)


def load_models(args, seeds):
    pairs, hashes = {}, {}
    for seed in seeds:
        pair, checksums = [], {}
        for name, root, constructor in (("heatmap", args.initial, AttachmentHeatmaps),
                                         ("relative", args.relative, RelativeAxisHeatmaps)):
            path = root / f"seed-{seed}" / "attachment.pt"
            state = torch.load(path, weights_only=True, map_location=DEVICE)
            if bool(state.get("relative_axis")) != (name == "relative"):
                raise ValueError(f"Unexpected checkpoint type in {path}")
            model = constructor().eval()
            model.load_state_dict(state["model"])
            pair.append(model)
            checksums[name] = sha256(path.read_bytes()).hexdigest()
        pairs[seed] = pair
        hashes[seed] = checksums
    return pairs, hashes


def prepare(root, rows, models, placement, size, scale, designs, validation):
    banks = reference_banks(rows)
    prepared = []
    for row in rows:
        design = row["name"].split("-", 2)[2] if validation else row["name"]
        if row["reference"] or design not in designs or (validation and row["split"] != "validation"):
            continue
        neutral = neutral_reference(banks[match_key(row)])
        prior, = target_guides(placement, root, row, neutral, size, scale, DEVICE)
        poses = {}
        for seed, pair in models.items():
            (centers, heatmap), (other, relative) = [landmarks(model, root, row, neutral, size) for model in pair]
            if not np.allclose(centers[0], other[0], atol=1e-4, rtol=0):
                raise ValueError("Both models must use the same predicted grip")
            axes = {"heatmap": heatmap, "relative": relative}
            fallback = np.asarray(prior["axes"][0][:2])
            poses[str(seed)] = {f"{direction}_{length}":
                                np.r_[centers[0], combine(axes[direction], axes[length], fallback)].tolist()
                                for direction, length in product(axes, repeat=2)}
        prepared.append({"row": row, "neutral": neutral, "prior": prior, "poses": poses})
    categories = {entry["row"]["category"] for entry in prepared}
    if categories != set(CATEGORIES):
        raise ValueError("All three equipment categories must be represented")
    return prepared


def score(root, prepared, visibility, thresholds, output=None, selection=None):
    scored = []
    for case in prepared:
        row, neutral, prior = (case[key] for key in ("row", "neutral", "prior"))
        art = image(root / neutral["folder"] / "unoccluded.png")
        original = neutral["parts"][0]
        base_file = base_path(root, row)
        body = image(base_file)
        folder = root / row["folder"]
        target = visible_target(image(folder / "unoccluded.png"), image(folder / "matte.png"))
        category = row["category"]

        def place(guide):
            warped = affine_fit(art, original, guide)
            return apply_visibility(visibility, body, warped, category, DEVICE, thresholds[category]["threshold"])

        starting = place(prior)
        results = {"folder": row["folder"], "category": category, "starting": silhouette_iou(starting, target),
                   "by_seed": {}}
        for seed, poses in case["poses"].items():
            layers = {name: place(guide_for(prior, pose)) for name, pose in poses.items()}
            results["by_seed"][seed] = {name: silhouette_iou(layer, target) for name, layer in layers.items()}
            if output is not None and (row["body"], row["view"], row["pose"]) == ("lean", "quarter", "cross-body"):
                dest = output / f"seed-{seed}" / "review" / category
                dest.mkdir(parents=True, exist_ok=True)
                chosen = layers[selection["category"][category]]
                shutil.copyfile(base_file, dest / "base.png")
                chosen.save(dest / "equipment.png")
                target.save(dest / "target.png")
                Image.alpha_composite(body, chosen).save(dest / "composite.png")
        scored.append(results)
    return scored


def report(rows, selection=None):
    results = {}
    for group in ("all", *CATEGORIES):
        cohort = [row for row in rows if group == "all" or row["category"] == group]
        stats = {"frames": len(cohort), "starting": mean(row["starting"] for row in cohort)}
        stats.update({method: mean(scores[method] for row in cohort for scores in row["by_seed"].values())
                      for method in COMBINATIONS})
        if selection:
            stats["selected_global"] = stats[selection["global"]]
            stats["selected_by_category"] = mean(scores[selection["category"][row["category"]]]
                                                 for row in cohort for scores in row["by_seed"].values())
        results[group] = stats
    return results


@torch.inference_mode()
def evaluate(args):
    config = json.loads(args.config.read_text())
    models, hashes = load_models(args, config["seeds"])
    baseline = torch.load(args.baseline, weights_only=True, map_location=DEVICE)
    placement, visibility = PlacementModel().eval(), build_visibility_model().eval()
    placement.load_state_dict(baseline["placement"])
    visibility.load_state_dict(baseline["visibility"])
    thresholds = baseline["report"]["visibility"]["thresholds"]
    size, scale, rows = read_frames(args.validation, grouped=True)
    validation = prepare(args.validation, rows, models, placement, size, scale, config["validation_designs"], True)
    valid_rows = score(args.validation, validation, visibility, thresholds)
    summaries = report(valid_rows)
    selection = {"global": max(COMBINATIONS, key=summaries["all"].get),
                 "category": {group: max(COMBINATIONS, key=summaries[group].get) for group in CATEGORIES}}
    result = {"validation": report(valid_rows, selection), "selected_on_validation": selection,
              "checkpoint_sha256": hashes}
    save_json(args.output / "frozen-selection.json", result)

    size, scale, rows = read_frames(args.holdout, grouped=False)
    test = prepare(args.holdout, rows, models, placement, size, scale, config["test_designs"], False)
    save_json(args.output / "test-poses.json", {entry["row"]["folder"]: entry["poses"] for entry in test})
    test_rows = score(args.holdout, test, visibility, thresholds, args.output, selection)
    result.update(test=report(test_rows, selection), test_frames=test_rows)
    save_json(args.output / "comparison.json", result)
    print(json.dumps({key: result[key] for key in ("selected_on_validation", "test")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("config", CONFIG), ("initial", OUTPUT), ("relative", RELATIVE), ("baseline", BASELINE),
                          ("validation", TRAIN), ("holdout", TEST_ROOT), ("output", RESULTS)):
        parser.add_argument(f"--{name}", type=Path, default=default)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    evaluate(args)


if __name__ == "__main__":
    main()
