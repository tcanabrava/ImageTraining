"""Refine grip and axis together at several possible attachment locations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from equipment_fitter.data import save_json
from measure_mpfb_equipment_variations import match_key
from mpfb_equipment_learning import image_channels
from train_attachment_shortlists import CATEGORIES, RelativeAxisHeatmaps, TRAIN, body_tile, points
from train_mpfb_equipment_fitting import base_path, image, neutral_reference, read_frames, reference_banks
from train_mpfb_weapon_guides import TEST_ROOT, conv, grid

EXTRACT_BATCH = 24
CONFIG = Path("configs/blender-joint-grip.json")
PARENT = Path("runs/blender-attachment-relative-axis")
OUTPUT = Path("runs/blender-joint-grip")


def read(path):
    return json.loads(Path(path).read_text())


def cohort(split, settings):
    root = TEST_ROOT if split == "test" else TRAIN
    size, scale, rows = read_frames(root, grouped=split != "test")
    banks = reference_banks(rows)
    designs = read(settings["parent"])[split + "_designs"]
    pairs = []
    for r in rows:
        if r["reference"] or r.get("split", "test") != split:
            continue
        name = r["name"] if split == "test" else r["name"].split("-", 2)[2]
        if name in designs:
            pairs.append((r, neutral_reference(banks[match_key(r)])))
    expected = {"train": 9216, "validation": 144, "test": 72}
    if len(pairs) != expected[split]:
        raise ValueError(f"Unexpected {split} cohort of {len(pairs)}")
    return root, size, scale, pairs


def hypotheses(logits, locations, grip):
    """Keep the global mean and local means around two separated peaks."""
    scores = logits.flatten(1)
    available = scores
    centers = [grip]
    for _ in range(2):
        peak = locations[available.argmax(1)]
        distances = (locations[None] - peak[:, None]).norm(dim=-1)
        local = scores.masked_fill(distances > 2.5 / 40, -torch.inf)
        centers.append(local.softmax(1) @ locations)
        available = available.masked_fill(distances < 4 / 40, -torch.inf)
    return torch.stack(centers, 1)


def crops(body, centers, side, fraction):
    # Pixel centers match the align_corners=False convention of the frozen encoder.
    offsets = (grid(side).permute(1, 2, 0) - 0.5) * fraction
    sampling = centers[:, :, None, None, :] + offsets
    sampled = F.grid_sample(body, sampling.flatten(1, 2) * 2 - 1, align_corners=False)
    return sampled.unflatten(2, (centers.shape[1], side)).transpose(1, 2).contiguous()


@torch.no_grad()
def extract(parent, data, settings, peak_offsets=None, *, images=None):
    root, size, _, pairs = data

    def native_input(path):
        return images[path][0] if images is not None else torch.from_numpy(image_channels(image(path)))

    def tile(path):
        return images[path][1] if images is not None else body_tile(path)

    batches = []
    for start in range(0, len(pairs), EXTRACT_BATCH):
        batch = pairs[start : start + EXTRACT_BATCH]
        paths = [base_path(root, r) for r, _ in batch]
        unique = list(dict.fromkeys(paths))
        indices = torch.tensor([unique.index(p) for p in paths])
        native = torch.stack([native_input(p) for p in unique])
        body = torch.stack([tile(p) for p in paths]).float() / 255
        ref = torch.stack([tile(base_path(root, r)) for _, r in batch]).float() / 255
        source = torch.stack(
            [torch.tensor(points(r["parts"][0], size), dtype=torch.float32) for _, r in batch]
        )
        cat = torch.tensor([CATEGORIES.index(r["category"]) for r, _ in batch])
        details = parent.encode(body, ref, source, cat)
        logits, pred = parent.inference(body, ref, source, cat)
        centers = hypotheses(logits[:, 0], parent.locations.flatten(1).T, pred[:, 0])
        codes = torch.eye(3).expand(len(batch), -1, -1)
        if peak_offsets is not None:
            # Alternate crops of the strongest peak keep its identity and global estimate.
            offsets = peak_offsets[start : start + len(batch)]
            centers = centers[:, 1:2] + offsets
            codes = codes[:, 1:2].expand(-1, centers.shape[1], -1)
        local = (
            F.grid_sample(details, centers[:, :, None] * 2 - 1, align_corners=False)
            .squeeze(-1)
            .transpose(1, 2)
        )
        context = F.adaptive_avg_pool2d(details, (3, 3)).flatten(1)
        global_features = torch.cat(
            [context, source.flatten(1), pred.flatten(1), F.one_hot(cat, 3).float()], 1
        )
        features = torch.cat(
            [
                global_features[:, None].expand(-1, centers.shape[1], -1),
                local,
                centers,
                (centers - pred[:, :1]) * 10,
                codes,
            ],
            2,
        )
        pack = dict(features=features, centers=centers, parent=pred)
        for name, inputs in (("coarse", body), ("native", native[indices].float() / 255)):
            if peak_offsets is not None and name == "coarse":
                continue
            patch = crops(inputs, centers, settings["patch_side"], settings["patch_fraction"])
            pack[name] = (patch * 255).round().byte()
        batches.append(pack)
    return {k: torch.cat([b[k] for b in batches]) for k in batches[0]}


def labels(data):
    _, size, _, pairs = data
    return torch.stack([torch.tensor(points(r["parts"][0], size), dtype=torch.float32) for r, _ in pairs])


def load_parent(seed, path=None):
    path = path or PARENT / f"seed-{seed}" / "attachment.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = RelativeAxisHeatmaps().eval()
    model.load_state_dict(state["model"])
    return model, sha256(path.read_bytes()).hexdigest()


class JointGrip(nn.Module):
    """Predict one grip correction, axis correction and confidence per patch."""

    def __init__(self, width):
        super().__init__()
        self.patch = nn.Sequential(
            conv(2, 12, 2),
            conv(12, 20, 2),
            conv(20, 24, 2),
            conv(24, 32),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
        )
        self.context = nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(32 * 9 + 96, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 5)
        )
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, std=0.005)

    def forward(self, features, patch, centers, parent):
        detail = self.patch(patch.flatten(0, 1).float() / 255).unflatten(0, centers.shape[:2])
        result = self.head(torch.cat([detail, self.context(features)], 2))
        grip = centers + 0.05 * result[..., :2]
        axis = (parent[:, 1] - parent[:, 0])[:, None] + 0.12 * result[..., 2:4]
        return torch.stack([grip, grip + axis], 2), result[..., 4]


def objective(pred, confidence, centers, target, *, transverse_weights=(5, 5)):
    # All hypotheses get local supervision. Favor those centered near the true mount.
    distance = (centers - target[:, :1]).norm(dim=-1)
    weights = (-distance / 0.025).softmax(1)
    gt = target[:, None].expand_as(pred)
    coordinate = F.smooth_l1_loss(pred, gt, beta=0.015, reduction="none").mean(-1)
    desired = gt[:, :, 1] - gt[:, :, 0]
    axis = pred[:, :, 1] - pred[:, :, 0]
    unit = F.normalize(desired, dim=-1, eps=0.005)
    cross = (pred - gt) * torch.stack([-unit[..., 1], unit[..., 0]], -1)[:, :, None]
    grip, end = cross.sum(-1).abs().unbind(-1)
    a, b = transverse_weights
    transverse = a * (grip + end) if a == b else a * grip + b * end
    angle = (1 - F.cosine_similarity(axis, desired, dim=-1, eps=0.005)) * (desired.norm(dim=-1) / 0.1).clamp(
        max=1
    )
    loss = 20 * coordinate[:, :, 0] + 8 * coordinate[:, :, 1] + transverse + 0.35 * angle
    return (weights * loss).sum(1).mean() + 0.12 * F.cross_entropy(confidence, weights)


def predict(model, pack, mode, idx):
    return model(pack["features"][idx], pack[mode][idx], pack["centers"][idx], pack["parent"][idx])


@torch.no_grad()
def infer(model, pack, mode):
    model.eval()
    pred, confidence = predict(model, pack, mode, slice(None))
    choice = confidence.argmax(1)
    return pred[torch.arange(len(choice)), choice], pred, choice


def fit(train, valid, targets, truth, mode, settings, seed, folder, digest):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    width = train["features"].shape[-1]
    model = JointGrip(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings["steps"], eta_min=0.0001)
    best = float("inf")
    trace = []
    for step in range(1, settings["steps"] + 1):
        model.train()
        idx = torch.randint(len(targets), (settings["batch_size"],), generator=generator)
        pred, confidence = predict(model, train, mode, idx)
        loss = objective(pred, confidence, train["centers"][idx], targets[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step % settings["check_every"] == 0 or step == settings["steps"]:
            selected, _, _ = infer(model, valid, mode)
            errors = (selected - truth).norm(dim=-1).mean(0)
            metric = float(errors.mean())
            trace.append(dict(step=step, loss=loss.item(), grip=float(errors[0]), endpoint=float(errors[1])))
            if metric < best:
                best = metric
                torch.save(
                    dict(
                        model=model.state_dict(),
                        width=width,
                        mode=mode,
                        seed=seed,
                        step=step,
                        settings=settings,
                        parent_sha256=digest,
                    ),
                    folder / f"{mode}.pt",
                )
            print(seed, mode, step, "validation mean error (384px)", round(metric * 384, 3), flush=True)
    save_json(folder / f"{mode}.json", trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    settings = read(CONFIG)
    training = cohort("train", settings)
    validation = cohort("validation", settings)
    for seed in settings["seeds"] if args.seed is None else [args.seed]:
        folder = OUTPUT / f"seed-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        parent, digest = load_parent(seed)
        train = extract(parent, training, settings)
        valid = extract(parent, validation, settings)
        targets, truth = labels(training), labels(validation)
        for mode in settings["modes"]:
            fit(train, valid, targets, truth, mode, settings, seed, folder, digest)


if __name__ == "__main__":
    main()
