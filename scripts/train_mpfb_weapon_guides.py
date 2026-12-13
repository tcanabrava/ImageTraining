"""Learn a grip heatmap and projected weapon axis from clean character artwork."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import shutil
from statistics import mean

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from equipment_fitter.training import select_device
from measure_mpfb_equipment_variations import match_key, select_reference, silhouette_iou, visible_target
from mpfb_equipment_learning import (
    PlacementModel, apply_visibility, build_visibility_model, image_channels, scaled_guide,
)
from train_mpfb_equipment_fitting import (
    base_path, fit_image, image, neutral_reference, read_frames, reference_banks, target_guides,
)


SIZE = 160
HEATMAP_SIZE = SIZE // 4
WEAPONS = ("sword", "axe")
TRAIN_ROOT = Path("runs/mpfb-equipment-training-full")
TEST_ROOT = Path("runs/mpfb-equipment-variations-576")
BASELINE = Path("runs/mpfb-equipment-fitting-full/equipment-fit.pt")
OUTPUT = Path("runs/mpfb-weapon-guides")


def grid(size):
    line = (torch.arange(size, dtype=torch.float32) + 0.5) / size
    yy, xx = torch.meshgrid(line, line, indexing="ij")
    return torch.stack((xx, yy), dim=0)


def marker_map(points, positions, sigma):
    delta = positions - points[..., :, None, None]
    return torch.exp(-delta.square().sum(dim=-3) / (2 * sigma**2))


def conv(inputs, outputs, stride=1, dilation=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride=stride, padding=dilation, dilation=dilation),
                         nn.GroupNorm(4, outputs), nn.SiLU())


class WeaponGuides(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(conv(6, 16, 2), conv(16, 24, 2), conv(24, 24))
        self.context = nn.Sequential(conv(24, 32, 2), conv(32, 48, 2), conv(48, 48, dilation=2))
        self.grip = nn.Sequential(conv(72, 32), nn.Conv2d(32, 1, 1))
        self.global_features = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(768, 96), nn.SiLU())
        self.axis = nn.Sequential(nn.Linear(96 + 72 + 4, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 2))
        self.register_buffer("image_grid", grid(SIZE))
        self.register_buffer("heatmap_grid", grid(HEATMAP_SIZE))
        nn.init.zeros_(self.axis[-1].weight)
        nn.init.zeros_(self.axis[-1].bias)

    def forward(self, body, reference, source):
        source_points = torch.stack((source[:, 0], source[:, 0] + source[:, 1]), dim=1)
        markers = marker_map(source_points, self.image_grid, sigma=0.024)
        features = self.encoder(torch.cat((body, reference, markers), dim=1))
        context = self.context(features)
        spatial = torch.cat((features, F.interpolate(context, size=features.shape[-2:], mode="bilinear",
                                                     align_corners=False)), dim=1)
        logits = self.grip(spatial)[:, 0]
        weights = logits.flatten(1).softmax(dim=-1)
        grip = weights @ self.heatmap_grid.flatten(1).T
        local = F.grid_sample(spatial, (grip * 2 - 1).view(-1, 1, 1, 2),
                              mode="bilinear", align_corners=False).flatten(1)
        axis = source[:, 1] + 0.3 * self.axis(torch.cat((self.global_features(context), local, source.flatten(1)), dim=1))
        return logits, grip, grip + axis


@lru_cache(maxsize=4096)
def clean_body(path):
    photo = image(path).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return torch.from_numpy(image_channels(photo))


class Examples(Dataset):
    def __init__(self, root, rows, split, size, scale):
        banks = reference_banks(rows)
        self.examples = []
        difficulty = []
        for row in rows:
            if row["split"] != split or row["reference"] or row["category"] not in WEAPONS:
                continue
            ref = neutral_reference(banks[match_key(row)])
            # The first row holds the mount and the second the main axis vector.
            source = scaled_guide(ref["parts"][0], size, scale)[:2, :2].contiguous()
            target_guide = scaled_guide(row["parts"][0], size, scale)
            target = target_guide[:2, :2].contiguous()
            self.examples.append((base_path(root, row), base_path(root, ref), source, target))
            grip_travel, endpoint_shift = (target - source).cumsum(dim=0).norm(dim=1)
            foreshortening = 1 - target[1].norm() / target_guide[1].norm()
            difficulty.append(float(grip_travel + endpoint_shift + 0.3 * foreshortening))
        self.difficulty = np.array(difficulty)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        body, reference, source, target = self.examples[index]
        return clean_body(body), clean_body(reference), source, target


def pixelize(images):
    reduced = F.interpolate(images, size=(48, 48), mode="area")
    gray, alpha = reduced.split(1, dim=1)
    alpha = (alpha >= 0.5).to(images.dtype)
    gray = gray.mul(15).round().div(15) * alpha
    return F.interpolate(torch.cat((gray, alpha), dim=1), size=images.shape[-2:], mode="nearest")


def loss_terms(model, batch, device, pixel_mix=0.0):
    body, ref, source, target = (item.to(device) for item in batch)
    body, ref = body.float() / 255, ref.float() / 255
    if pixel_mix:
        chosen = torch.rand(len(body), 1, 1, 1, device=device) < pixel_mix
        body = torch.where(chosen, pixelize(body), body)
        ref = torch.where(chosen, pixelize(ref), ref)
    logits, grip, endpoint = model(body, ref, source)
    response = marker_map(target[:, 0], model.heatmap_grid, sigma=0.018).flatten(1)
    response = response / response.sum(dim=1, keepdim=True).clamp_min(1e-8)
    heat_loss = -(response * logits.flatten(1).log_softmax(dim=1)).sum(dim=1).mean()
    grip_loss = (grip - target[:, 0]).abs().mean()
    endpoint_loss = (endpoint - target.sum(dim=1)).abs().mean()
    return 0.23 * heat_loss + 8 * grip_loss + 6 * endpoint_loss, grip_loss, endpoint_loss


def train(args):
    size, scale, rows = read_frames(args.training, grouped=True)
    train_set, validation = [Examples(args.training, rows, name, size, scale) for name in ("train", "validation")]
    if not len(train_set) or not len(validation):
        raise ValueError("Both weapon training and validation cohorts are required.")
    device = select_device(args.device)
    model = WeaponGuides().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0014, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.00015)
    rng = np.random.default_rng(args.seed)
    difficult = np.flatnonzero(train_set.difficulty >= np.quantile(train_set.difficulty, 2 / 3))
    # Evaluate all reserved validation poses for checkpoint selection.
    batches = list(torch.utils.data.DataLoader(validation, batch_size=args.batch_size))
    best_loss, best_weights, trace = float("inf"), None, []
    for step in range(1, args.steps + 1):
        model.train()
        indices = rng.integers(len(train_set), size=args.batch_size)
        if args.sampling == "hard-poses":
            indices[:args.batch_size // 2] = rng.choice(difficult, size=args.batch_size // 2)
        batch = torch.utils.data.default_collate([train_set[index] for index in indices])
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = loss_terms(model, batch, device, pixel_mix=args.pixel_mix)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                values = [tuple(float(metric) for metric in loss_terms(model, batch, device)) for batch in batches]
            validation_loss, grip, end = [mean(column) for column in zip(*values, strict=True)]
            trace.append({"step": step, "validation_loss": validation_loss, "grip_error": grip, "endpoint_error": end})
            print(f"{step}/{args.steps} train {float(loss.detach()):.4f}, validation {validation_loss:.4f}, "
                  f"grip {grip:.4f}, axis end {end:.4f}", flush=True)
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    report = {"device": str(device), "seed": args.seed, "sampling": args.sampling, "pixel_mix": args.pixel_mix,
              "training_examples": len(train_set), "validation_examples": len(validation),
              "best_step": min(trace, key=lambda row: row["validation_loss"])["step"], "trace": trace}
    torch.save({"model": best_weights, "report": report}, args.output / "weapon-guides.pt")
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def basis(vector):
    unit = vector / np.linalg.norm(vector)
    return np.column_stack((unit, (-unit[1], unit[0])))


def correct_guide(guide, grip, endpoint):
    """Move the grip and align the projected blade length while retaining its width."""
    axes = np.array(guide["axes"])
    current = axes[0, :2].copy()
    desired = endpoint - grip
    first, last = np.linalg.norm(current), np.linalg.norm(desired)
    if min(first, last) > 0.5:
        ratio = np.clip(last / first, 0.2, 5)
        transfer = basis(desired) @ np.diag((ratio, 1)) @ basis(current).T
        axes[:, :2] = axes[:, :2] @ transfer.T
    return {"origin": [*grip, guide["origin"][2]], "axes": axes.tolist()}


@torch.no_grad()
def evaluate(args):
    size, scale, rows = read_frames(args.holdout, grouped=False)
    banks = reference_banks(rows)
    device = select_device(args.device)
    weights = torch.load(args.checkpoint, map_location=device, weights_only=True)
    baseline = torch.load(args.baseline, map_location=device, weights_only=True)
    model = WeaponGuides().to(device)
    placement = PlacementModel().to(device)
    visibility = build_visibility_model().to(device)
    for module, state in ((model, weights["model"]), (placement, baseline["placement"]),
                          (visibility, baseline["visibility"])):
        module.load_state_dict(state)
        module.eval()
    comparisons = []
    thresholds = baseline["report"]["visibility"]["thresholds"]
    review_root = args.output / "review"
    for row in rows:
        if row["reference"] or row["category"] not in WEAPONS:
            continue
        bank = banks[match_key(row)]
        neutral = neutral_reference(bank)
        guide, = target_guides(placement, args.holdout, row, neutral, size, scale, device)
        reference = select_reference(bank, {**row, "parts": [guide]}, size / scale)
        folder = args.holdout / row["folder"]
        body_path, ref_path = (base_path(args.holdout, item) for item in (row, neutral))
        images = [clean_body(path).to(device, dtype=torch.float32).unsqueeze(0) / 255 for path in (body_path, ref_path)]
        source = scaled_guide(neutral["parts"][0], size, scale)[:2, :2].unsqueeze(0).to(device)
        _, grip, endpoint = model(*images, source)
        grip, endpoint = (point[0].cpu().numpy() * size for point in (grip, endpoint))
        new_guide = correct_guide(guide, grip, endpoint)
        moved_guide = {**guide, "origin": [*grip, guide["origin"][2]]}
        body = image(body_path)
        target = visible_target(image(folder / "unoccluded.png"), image(folder / "matte.png"))
        scores = {}
        for name, pose in (("baseline", guide), ("grip_only", moved_guide), ("two_guides", new_guide)):
            layer = fit_image(args.holdout, reference, {**row, "parts": [pose]}, size)
            result = apply_visibility(visibility, body, layer, row["category"], device,
                                      thresholds[row["category"]]["threshold"])
            scores[name] = silhouette_iou(result, target)
        if (row["body"], row["view"], row["pose"]) == ("lean", "quarter", "cross-body"):
            review = review_root / row["category"] / row["name"]
            review.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(body_path, review / "base.png")
            result.save(review / "equipment.png")
            target.save(review / "target.png")
        exact = row["parts"][0]
        exact_grip = np.array(exact["origin"][:2])
        exact_end = exact_grip + exact["axes"][0][:2]
        comparisons.append({"folder": row["folder"], "category": row["category"], **scores,
                            "grip_error_px": float(np.linalg.norm(grip - exact_grip)),
                            "endpoint_error_px": float(np.linalg.norm(endpoint - exact_end))})
        if args.limit and len(comparisons) >= args.limit:
            break
    scores = {}
    for category in WEAPONS:
        group = [row for row in comparisons if row["category"] == category]
        if group:
            scores[category] = {"frames": len(group),
                                **{key: round(mean(row[key] for row in group), 6) for key in
                                   ("baseline", "grip_only", "two_guides", "grip_error_px", "endpoint_error_px")},
                                "improved_by_two_points": sum(row["two_guides"] - row["baseline"] >= 0.02 for row in group),
                                "declined_by_two_points": sum(row["baseline"] - row["two_guides"] >= 0.02 for row in group)}
    data = {"training": weights["report"], "canvas": size, "by_category": scores, "frames": comparisons}
    (args.output / "comparison.json").write_text(json.dumps(data, indent=2) + "\n")
    if review_root.is_dir():
        shutil.make_archive(str(args.output / "layer-review"), "zip", review_root)
    print(json.dumps(scores, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=TRAIN_ROOT)
    parser.add_argument("--holdout", type=Path, default=TEST_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling", choices=("uniform", "hard-poses"), default="uniform")
    parser.add_argument("--pixel-mix", type=float, default=0.0)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a trained weapon checkpoint.")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if min(args.threads, args.steps, args.batch_size) < 1:
        parser.error("Threads, steps, and batch size must be positive.")
    if args.seed < 0 or not 0 <= args.pixel_mix <= 1:
        parser.error("Seed must be nonnegative and pixel mix must be between zero and one.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.checkpoint:
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
