"""Train reference-guided equipment placement and visibility on separate body profiles."""

import argparse
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import shutil
from statistics import mean

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from equipment_fitter.training import select_device
from measure_mpfb_equipment_variations import (
    composite_parts, fit_parts, match_key, select_reference, silhouette_iou, visible_target,
)
from mpfb_equipment_learning import (
    CATEGORIES, MASK_SIZE, PlacementModel, apply_visibility, attachment_code, body_tile, build_visibility_model,
    mask_inputs, native_guide, part_box, placement_loss, scaled_guide, visibility_loss,
)


TRAIN = Path("runs/mpfb-equipment-training-pilot")
HOLDOUT = Path("runs/mpfb-equipment-variations-576")
OUTPUT = Path("runs/mpfb-equipment-fitting")
METHODS = (
    "static_reference", "learned_placement", "learned_fit", "simulated_anchor_fit",
    "rig_placement", "rig_fit", "visibility_control",
)


def image(path):
    with Image.open(path) as source:
        return source.convert("RGBA")


def read_frames(root, grouped):
    files = sorted(root.glob("*/frames.json")) if grouped else [root / "frames.json"]
    documents = [json.loads(path.read_text()) for path in files]
    if not documents:
        raise ValueError(f"No completed profiles in {root}")
    dimensions = {(data["size"], data["ortho_scale"]) for data in documents}
    if len(dimensions) != 1:
        raise ValueError("Inconsistent render dimensions.")
    size, ortho_scale = dimensions.pop()
    return size, ortho_scale, [row for data in documents for row in data["frames"]]


def reference_banks(rows):
    banks = defaultdict(list)
    for row in rows:
        if row["reference"]:
            banks[match_key(row)].append(row)
    return banks


def neutral_reference(bank):
    return next(row for row in bank if row["pose"] == "neutral")


def base_path(root, row):
    return (root / row["folder"]).parent / "base.png"


def fit_image(root, reference, row, size):
    return composite_parts(fit_parts(reference, row, root), (size, size))


class PlacementExamples(Dataset):
    def __init__(self, root, rows, split, size, ortho_scale):
        banks = reference_banks(rows)
        examples = []
        for row in rows:
            if row["reference"] or row["split"] != split:
                continue
            ref = neutral_reference(banks[match_key(row)])
            for index, (first, last) in enumerate(zip(ref["parts"], row["parts"], strict=True)):
                examples.append((base_path(root, row), base_path(root, ref),
                                 scaled_guide(first, size, ortho_scale), scaled_guide(last, size, ortho_scale),
                                 attachment_code(row["category"], index)))
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        target, ref, initial, final, part = self.examples[index]
        return body_tile(target), body_tile(ref), initial, final, part


class VisibilityExamples(Dataset):
    def __init__(self, root, rows, split):
        self.root = root
        self.rows = [row for row in rows if row["split"] == split and not row["reference"]
                     and row["clip"] != "geometry"]

    def __len__(self):
        return len(self.rows)

    @lru_cache(maxsize=1400)
    def __getitem__(self, index):
        row = self.rows[index]
        folder = self.root / row["folder"]
        body = image(base_path(self.root, row))
        layer = image(folder / "unoccluded.png")
        target = visible_target(layer, image(folder / "matte.png"))
        box = part_box(layer)
        if box is None:
            raise ValueError(f"Unoccluded reference is empty in {folder}")
        data = mask_inputs(body, layer, box, row["category"])
        target = target.getchannel("A").crop(box).resize((MASK_SIZE, MASK_SIZE), Image.Resampling.BILINEAR)
        return data, torch.from_numpy(np.array(target)[None])


def get_loss(model, batch, device, stage):
    if stage == "placement":
        body, ref, source, target, code = (tensor.to(device) for tensor in batch)
        result = model(body.float() / 255, ref.float() / 255, source, code)
        return placement_loss(result, target)
    data, target = (tensor.to(device, dtype=torch.float32) / 255 for tensor in batch)
    return visibility_loss(model(data), data, target)


def optimize(model, training, validation, steps, batch_size, device, stage):
    if not len(training) or not len(validation):
        raise ValueError(f"{stage} requires completed training and validation cohorts.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00015)
    random = np.random.default_rng(42)
    # Keep one fixed deterministic validation sample across epochs and runs.
    by_index = np.linspace(0, len(validation) - 1, min(len(validation), 192), dtype=int)
    valid_batches = list(torch.utils.data.DataLoader(torch.utils.data.Subset(validation, by_index), batch_size=batch_size))
    best_loss, best_weights, logs = float("inf"), None, []
    for step in range(1, steps + 1):
        model.train()
        chosen = random.integers(0, len(training), size=batch_size)
        batch = torch.utils.data.default_collate([training[index] for index in chosen])
        optimizer.zero_grad(set_to_none=True)
        loss = get_loss(model, batch, device, stage)
        loss.backward()
        nn_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                score = mean(float(get_loss(model, batch, device, stage)) for batch in valid_batches)
            row = {"step": step, "training_loss": float(loss.detach()), "validation_loss": score,
                   "gradient_norm": float(nn_norm)}
            logs.append(row)
            print(f"{stage} {step}/{steps} train {row['training_loss']:.4f}, validation {score:.4f}", flush=True)
            if score < best_loss:
                best_loss, best_weights = score, deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    model.eval()
    return {"training_examples": len(training), "validation_examples": len(validation),
            "best_step": min(logs, key=lambda row: row["validation_loss"])["step"], "trace": logs}


@torch.no_grad()
def visibility_thresholds(model, validation, device):
    candidates = (0.0, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
    stats = {category: defaultdict(list) for category in CATEGORIES}
    for data, labels in torch.utils.data.DataLoader(validation, batch_size=12):
        data, labels = (tensor.to(device, dtype=torch.float32) / 255 for tensor in (data, labels))
        confidence = model(data).sigmoid()
        body, gear = data[:, 1:2], data[:, 2:3]
        category = data[:, 3:, 0, 0].argmax(dim=1).tolist()
        target = labels >= 0.5
        for threshold in candidates:
            mask = gear * (1 - body * (confidence < threshold)) >= 0.5
            dims = (1, 2, 3)
            union = (mask | target).sum(dims)
            scores = torch.where(union > 0, (mask & target).sum(dims) / union.clamp_min(1), 1)
            for index, value in zip(category, scores.tolist(), strict=True):
                stats[CATEGORIES[index]][threshold].append(value)
    result = {}
    for category, thresholds in stats.items():
        if not thresholds:
            continue
        results = {threshold: round(mean(scores), 6) for threshold, scores in thresholds.items()}
        selected = max(results, key=results.get)
        result[category] = {"threshold": selected, "validation_iou": results[selected],
                            "uncut_validation_iou": results[0.0]}
    return result


def train(args, device, placement, visibility):
    size, scale, rows = read_frames(args.training, grouped=True)
    report = {"render_size": size,
              "unique_clean_training_frames": len({base_path(args.training, row) for row in rows
                                                   if row["split"] == "train" and not row["reference"]}),
              "training_profiles": sorted({row["body"] for row in rows if row["split"] == "train"}),
              "validation_profiles": sorted({row["body"] for row in rows if row["split"] == "validation"})}
    subsets = ("train", "validation")
    geometry = [PlacementExamples(args.training, rows, split, size, scale) for split in subsets]
    report["placement"] = optimize(placement, *geometry, args.placement_steps, args.batch_size, device, "placement")
    masks = [VisibilityExamples(args.training, rows, split) for split in subsets]
    report["visibility"] = optimize(visibility, *masks, args.mask_steps, min(args.batch_size, 12), device, "visibility")
    report["visibility"]["thresholds"] = visibility_thresholds(visibility, masks[1], device)
    return report


@torch.no_grad()
def target_guides(model, root, row, neutral, size, ortho_scale, device):
    count = len(neutral["parts"])
    inputs = []
    for item in (row, neutral):
        inputs.append(body_tile(base_path(root, item)).to(device, dtype=torch.float32).unsqueeze(0)
                      .expand(count, -1, -1, -1) / 255)
    source = torch.stack([scaled_guide(guide, size, ortho_scale) for guide in neutral["parts"]]).to(device)
    codes = torch.stack([attachment_code(row["category"], index) for index in range(count)]).to(device)
    predictions = model(*inputs, source, codes)
    return [native_guide(guide, size, ortho_scale) for guide in predictions]


def score_frame(root, row, bank, size, ortho_scale, placement, visibility, device, thresholds):
    folder = root / row["folder"]
    body = image(base_path(root, row))
    art = image(folder / "unoccluded.png")
    target = visible_target(art, image(folder / "matte.png"))
    neutral = neutral_reference(bank)
    guessed = {**row, "parts": target_guides(placement, root, row, neutral, size, ortho_scale, device)}
    pixels_per_unit = size / ortho_scale
    predicted_reference = select_reference(bank, guessed, pixels_per_unit)
    rig_reference = select_reference(bank, row, pixels_per_unit)
    raw = fit_image(root, predicted_reference, guessed, size)
    rig = fit_image(root, rig_reference, row, size)
    # One exact target mark is a diagnostic for placement, not an input to the
    # exported fit. The predicted orientations and part offsets still apply.
    correction = np.array(row["parts"][0]["origin"][:2]) - guessed["parts"][0]["origin"][:2]
    moved = [{**part, "origin": [*(np.array(part["origin"][:2]) + correction), part["origin"][2]]}
             for part in guessed["parts"]]
    marked = fit_image(root, predicted_reference, {**guessed, "parts": moved}, size)
    category = row["category"]
    threshold = thresholds.get(category, {}).get("threshold", 0.5)
    variants = dict(zip(METHODS, (
        image(root / neutral["folder"] / "unoccluded.png"), raw,
        apply_visibility(visibility, body, raw, category, device, threshold),
        apply_visibility(visibility, body, marked, category, device, threshold),
        rig, apply_visibility(visibility, body, rig, category, device, threshold),
        apply_visibility(visibility, body, art, category, device, threshold),
    ), strict=True))
    result = {key: row[key] for key in ("body", "view", "pose", "name", "category", "folder")}
    result["reference_pose"] = predicted_reference["pose"]
    result["visible_iou"] = {name: silhouette_iou(layer, target) for name, layer in variants.items()}
    result["unoccluded_iou"] = {name: silhouette_iou(variants[name], art) for name in
                                ("static_reference", "learned_placement", "rig_placement")}
    result["anchor_error_px"] = float(np.mean([
        np.linalg.norm(np.array(a["origin"][:2]) - b["origin"][:2])
        for a, b in zip(guessed["parts"], row["parts"], strict=True)
    ]))
    low_target = target.resize((96, 96), Image.Resampling.LANCZOS)
    result["learned_fit_at_96"] = silhouette_iou(variants["learned_fit"].resize(low_target.size, Image.Resampling.LANCZOS),
                                                 low_target)
    return result, variants["learned_fit"], target


def stats(rows):
    return {"frames": len(rows),
            "visible_iou": {name: round(mean(row["visible_iou"][name] for row in rows), 6) for name in METHODS},
            "unoccluded_iou": {name: round(mean(row["unoccluded_iou"][name] for row in rows), 6)
                               for name in rows[0]["unoccluded_iou"]},
            "anchor_error_px": round(mean(row["anchor_error_px"] for row in rows), 4),
            "learned_fit_at_96": round(mean(row["learned_fit_at_96"] for row in rows), 6),
            "at_least_90": sum(row["visible_iou"]["learned_fit"] >= 0.90 for row in rows)}


def evaluate(args, device, placement, visibility, thresholds):
    root = args.holdout
    size, ortho_scale, frames = read_frames(root, grouped=False)
    banks = reference_banks(frames)
    groups, rows = defaultdict(list), []
    archive = args.output / "review"
    for row in frames:
        if row["reference"]:
            continue
        result, fitted, target = score_frame(root, row, banks[match_key(row)], size, ortho_scale,
                                             placement, visibility, device, thresholds)
        rows.append(result)
        groups[row["category"]].append(result)
        if (row["body"], row["view"], row["pose"]) == ("lean", "quarter", "cross-body"):
            review = archive / row["category"] / row["name"]
            review.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base_path(root, row), review / "base.png")
            fitted.save(review / "equipment.png")
            target.save(review / "target.png")
        if args.limit and len(rows) == args.limit:
            break
    if archive.is_dir():
        shutil.make_archive(str(args.output / "layer-review"), "zip", archive)
    if not rows:
        raise ValueError(f"No test frames in {root}")
    (args.output / "frames.json").write_text(json.dumps(rows, indent=2) + "\n")
    summary = {"canvas": size, "overall": stats(rows), "by_category": {name: stats(group) for name, group in groups.items()}}
    probe = root / "checkpoint-probe" / "frames.json"
    if probe.is_file():
        key = lambda row: (row["body"], row["view"], row["pose"], row["name"])
        prior = {key(row): row["frozen_unet"] for row in json.loads(probe.read_text())}
        comparable = []
        for row in rows:
            if key(row) in prior:
                comparable.append((row["learned_fit_at_96"], prior[key(row)]))
        if comparable:
            summary["matched_frozen_probe"] = {
                "frames": len(comparable), "learned_fit": round(mean(a for a, _ in comparable), 6),
                "frozen_unet": round(mean(b for _, b in comparable), 6),
                "improved_by_two_points": sum(a - b >= 0.02 for a, b in comparable),
                "declined_by_two_points": sum(b - a >= 0.02 for a, b in comparable),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=TRAIN)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--placement-steps", type=int, default=700)
    parser.add_argument("--mask-steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint", type=Path, help="Reuse a trained checkpoint for evaluation.")
    parser.add_argument("--limit", type=int, help="Limit evaluation frames for a smoke run.")
    args = parser.parse_args()
    if min(args.threads, args.placement_steps, args.mask_steps, args.batch_size) < 1:
        parser.error("Threads, steps, and batch size must be positive.")
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    placement = PlacementModel().to(device)
    visibility = build_visibility_model().to(device)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location=device, weights_only=True)
        placement.load_state_dict(state["placement"])
        visibility.load_state_dict(state["visibility"])
        report = state["report"]
    else:
        report = train(args, device, placement, visibility)
        torch.save({"placement": placement.state_dict(), "visibility": visibility.state_dict(), "report": report},
                   args.output / "equipment-fit.pt")
    placement.eval()
    visibility.eval()
    thresholds = report["visibility"].get("thresholds", {})
    summary = {"training": report, **evaluate(args, device, placement, visibility, thresholds)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "training"}, indent=2))


if __name__ == "__main__":
    main()
