"""Train two landmark heatmaps using projected Blender attachment guides."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from equipment_fitter.data import save_json
from mpfb_equipment_learning import image_channels
from measure_mpfb_equipment_variations import match_key
from train_mpfb_equipment_fitting import base_path, neutral_reference, read_frames, reference_banks
from train_mpfb_weapon_guides import conv, grid, marker_map


CONFIG = Path("configs/blender-attachment-shortlists.json")
TRAIN = Path("runs/mpfb-equipment-training-full")
OUTPUT = Path("runs/blender-attachment-shortlists")
CATEGORIES = ("sword", "axe", "shield")
SIZE = 80
MAP_SIZE = SIZE // 2


def points(guide, size):
    grip = np.asarray(guide["origin"][:2])
    return np.stack((grip, grip + guide["axes"][0][:2])) / size


@lru_cache(maxsize=512)
def body_tile(path):
    with Image.open(path) as art:
        image = art.convert("RGBA").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return torch.from_numpy(image_channels(image))


class AttachmentHeatmaps(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(conv(6 + len(CATEGORIES), 16, 2), conv(16, 24))
        self.context = nn.Sequential(conv(24, 32, 2), conv(32, 36, dilation=2), conv(36, 36, dilation=3))
        self.head = nn.Sequential(conv(60, 24), nn.Conv2d(24, 2, 1))
        self.register_buffer("pixels", grid(SIZE))
        self.register_buffer("locations", grid(MAP_SIZE))

    def forward(self, body, reference, source, category):
        return self.head(self.encode(body, reference, source, category))

    def encode(self, body, reference, source, category):
        markers = marker_map(source, self.pixels, sigma=0.024)
        codes = F.one_hot(category, num_classes=len(CATEGORIES)).to(body.dtype)
        images = torch.cat((body, reference, markers, codes[:, :, None, None].expand(-1, -1, SIZE, SIZE)), dim=1)
        detail = self.encoder(images)
        context = F.interpolate(self.context(detail), size=detail.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((detail, context), dim=1)

    def inference(self, body, reference, source, category):
        logits = self(body, reference, source, category)
        return logits, predict(self, logits)


class RelativeAxisHeatmaps(AttachmentHeatmaps):
    """Keep the original grip distribution and learn a grip-relative axis."""

    def __init__(self):
        super().__init__()
        self.axis = nn.Sequential(nn.Linear(60 * 16 + 60 + 4 + len(CATEGORIES), 96),
                                  nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 2))
        nn.init.zeros_(self.axis[-1].weight)
        nn.init.zeros_(self.axis[-1].bias)

    def inference(self, body, reference, source, category):
        details = self.encode(body, reference, source, category)
        logits = self.head(details)
        grip, _ = predict(self, logits).unbind(dim=1)
        local = F.grid_sample(details, (grip * 2 - 1).view(-1, 1, 1, 2), align_corners=False).flatten(1)
        context = F.adaptive_avg_pool2d(details, (4, 4)).flatten(1)
        code = F.one_hot(category, num_classes=len(CATEGORIES)).to(body.dtype)
        features = torch.cat((context, local, source.flatten(1), code), dim=1)
        axis = source[:, 1] - source[:, 0] + 0.3 * self.axis(features)
        return logits, torch.stack((grip, grip + axis), dim=1)


class Examples:
    def __init__(self, root, size, rows, split, designs):
        banks = reference_banks(rows)
        self.metadata = [row for row in rows if row["split"] == split and not row["reference"]
                         and row["category"] in CATEGORIES and row["name"].split("-", 2)[2] in designs]
        self.samples = []
        for row in self.metadata:
            neutral = neutral_reference(banks[match_key(row)])
            self.samples.append((base_path(root, row), base_path(root, neutral),
                                 torch.tensor(points(neutral["parts"][0], size), dtype=torch.float32),
                                 torch.tensor(points(row["parts"][0], size), dtype=torch.float32),
                                 CATEGORIES.index(row["category"])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        base, reference, source, target, category = self.samples[index]
        return body_tile(base), body_tile(reference), source, target, category


def predict(model, logits):
    return logits.flatten(2).softmax(dim=-1) @ model.locations.flatten(1).T


def training_loss(model, batch):
    body, ref, source, target, category = batch
    flip = torch.rand(len(body)) < 0.5
    body = torch.where(flip[:, None, None, None], body.flip(-1), body)
    ref = torch.where(flip[:, None, None, None], ref.flip(-1), ref)
    source = torch.where(flip[:, None, None], source * source.new_tensor([-1, 1]) + source.new_tensor([1, 0]), source)
    target = torch.where(flip[:, None, None], target * target.new_tensor([-1, 1]) + target.new_tensor([1, 0]), target)
    logits, prediction = model.inference(body.float() / 255, ref.float() / 255, source, category)
    if isinstance(model, RelativeAxisHeatmaps):
        desired = target[:, 1] - target[:, 0]
        axis = prediction[:, 1] - prediction[:, 0]
        length = desired.norm(dim=1).clamp_min(0.005)
        direction_loss = (1 - F.cosine_similarity(axis, desired, dim=1, eps=0.005)) * (length / 0.1).clamp(max=1)
        length_loss = F.smooth_l1_loss(axis.norm(dim=1).clamp_min(0.005).log(), length.log(), beta=0.2)
        return (8 * F.smooth_l1_loss(axis, desired, beta=0.025) +
                0.2 * direction_loss.mean() + 0.1 * length_loss)
    expected = marker_map(target, model.locations, sigma=0.023).flatten(2)
    expected = expected / expected.sum(dim=2, keepdim=True).clamp_min(1e-8)
    cross_entropy = -(expected * logits.flatten(2).log_softmax(dim=2)).sum(dim=2).mean()
    return cross_entropy + 6 * F.smooth_l1_loss(prediction, target, beta=0.035)


@torch.inference_mode()
def validate(model, batches, native_size):
    model.eval()
    errors = []
    for body, ref, source, target, category in batches:
        _, predicted = model.inference(body.float() / 255, ref.float() / 255, source, category)
        errors.append((predicted - target).norm(dim=2) * native_size)
    values = torch.cat(errors)
    return {"grip_error_px": float(values[:, 0].mean()), "axis_endpoint_error_px": float(values[:, 1].mean())}


def describe(cohort):
    return {"examples": len(cohort), "bodies": sorted({row["body"] for row in cohort.metadata}),
            "by_category": dict(Counter(row["category"] for row in cohort.metadata)),
            "by_clip": dict(Counter(row["clip"] for row in cohort.metadata))}


def fit(train, validation, size, config, seed, output, axis_initialization=None):
    torch.manual_seed(seed)
    engine = np.random.default_rng(seed)
    model = AttachmentHeatmaps() if axis_initialization is None else RelativeAxisHeatmaps()
    initialization_hash = None
    if axis_initialization is not None:
        state = torch.load(axis_initialization, weights_only=True, map_location="cpu")
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        if unexpected or set(missing) != {f"axis.{name}" for name in model.axis.state_dict()}:
            raise ValueError("Axis initialization requires an original attachment checkpoint")
        model.requires_grad_(False)
        model.axis.requires_grad_(True)
        initialization_hash = sha256(axis_initialization.read_bytes()).hexdigest()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0015, weight_decay=0.001)
    steps = config["steps"]
    batch_size = config["batch_size"]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00015)
    checks = list(torch.utils.data.DataLoader(validation, batch_size=batch_size))
    best_error = float("inf")
    trace = []
    for step in range(1, steps + 1):
        model.train()
        examples = [train[index] for index in engine.integers(len(train), size=batch_size)]
        loss = training_loss(model, torch.utils.data.default_collate(examples))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == steps:
            values = validate(model, checks, size)
            error = mean(values.values())
            trace.append({"step": step, "training_loss": float(loss.detach()), **values})
            if error < best_error:
                best_error = error
                torch.save({"model": model.state_dict(), "seed": seed, "step": step,
                            "validation": values, "relative_axis": axis_initialization is not None},
                           output / "attachment.pt")
            print(f"seed {seed} step {step}/{steps}, validation landmark error {error:.2f} px", flush=True)
    return {"seed": seed, "best_validation_mean_error_px": best_error, "trace": trace,
            "axis_initialization_sha256": initialization_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--training", type=Path, default=TRAIN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, help="Run a single seed from the configuration.")
    parser.add_argument("--axis-initialize", type=Path, help="Directory holding the original seed checkpoints.")
    parser.add_argument("--steps", type=int, help="Override the configured update count.")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    if args.steps is not None:
        settings["steps"] = args.steps
    if settings["steps"] < 1:
        parser.error("The training update count must be positive")
    if args.axis_initialize is not None and args.axis_initialize.resolve() == args.output.resolve():
        parser.error("Axis training must write to a different directory from its initial checkpoints")
    selections = [set(settings[f"{split}_designs"]) for split in ("train", "validation", "test")]
    if len(set.union(*selections)) != sum(map(len, selections)):
        raise ValueError("The training, validation and test prototypes must be distinct")
    if args.seed is not None and args.seed not in settings["seeds"]:
        parser.error("--seed must be listed in the configuration")
    torch.set_num_threads(args.threads)
    size, _, rows = read_frames(args.training, grouped=True)
    train, validation = [Examples(args.training, size, rows, split, designs)
                         for split, designs in zip(("train", "validation"), selections[:2], strict=True)]
    if not len(train) or not len(validation):
        raise ValueError("Both landmark training cohorts must contain examples")
    if {r["body"] for r in train.metadata} & {r["body"] for r in validation.metadata}:
        raise ValueError("Validation body profiles overlap with training")
    split = {"train": describe(train), "validation": describe(validation)}
    for seed in settings["seeds"] if args.seed is None else [args.seed]:
        output = args.output / f"seed-{seed}"
        output.mkdir(parents=True, exist_ok=True)
        initial = None if args.axis_initialize is None else args.axis_initialize / f"seed-{seed}" / "attachment.pt"
        report = fit(train, validation, size, settings, seed, output, initial)
        save_json(output / "training.json", {"split": split, **report})


if __name__ == "__main__":
    main()
