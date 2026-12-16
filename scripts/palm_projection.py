"""Local palm orientation from native pixels, with synthetic initial errors for training."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import palm_features as palm
import train_dense_palm as dense
import train_joint_grip as joint
import wrist_features as wrist

CONFIG = Path("configs/blender-palm-projection.json")
OUTPUT = Path("runs/blender-palm-projection")
WINDOW = 112
SIDE = 48
FRACTION = 0.09


def native_window(image, grip):
    """Integer crop without resampling. Return the actual top-left pixel edge."""
    start = (grip - WINDOW / 2).floor().long()
    x, y = start.tolist()
    patch = image.crop((x, y, x + WINDOW, y + WINDOW))
    return torch.from_numpy(joint.image_channels(patch)), start


def unit_axes(part, pixel_scale):
    axes = np.array(part["axes"])
    axes[:, 2] *= pixel_scale
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


def training_set(dataset):
    root, size, scale, pairs = dataset
    seen = {}
    patches, offsets, axes = [], [], []
    for row, _ in pairs:
        path = joint.base_path(root, row)
        guide = row["parts"][0]
        grip = torch.tensor(guide["origin"][:2])
        basis = unit_axes(guide, size / scale)
        if path in seen:
            first, target = seen[path]
            if not torch.allclose(first, grip, atol=0.001) or not np.allclose(target, basis, atol=0.001):
                raise ValueError(f"Different palm annotations on {path}")
            continue
        seen[path] = (grip, basis)
        patch, start = native_window(joint.image(path), grip)
        patches.append(patch)
        offsets.append(grip - start)
        axes.append(basis)
    if len(seen) * 2 != len(pairs):
        raise ValueError("Incomplete design pairs")
    return dict(
        patches=torch.stack(patches),
        grip=torch.stack(offsets),
        size=torch.full((len(seen),), float(size)),
        axes=torch.tensor(np.stack(axes), dtype=torch.float32),
    )


def prepare(source):
    cfg = joint.read(CONFIG)
    if source == "base":
        groups = [
            palm.cohort("train"),
            wrist.extra(joint.read(wrist.CONFIG)),
            wrist.extra(joint.read(dense.CONFIG), dense.OUTPUT, (576, 2.64)),
        ]
        count = 7104
    elif source == "continuous":
        groups = [wrist.extra(cfg, OUTPUT, (576, 2.64))]
        count = 8 * len(cfg["camera_azimuths"]) * cfg["arm_count"]
    else:
        raise ValueError(source)
    parts = [training_set(g) for g in groups]
    data = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    if len(data["axes"]) != count:
        raise ValueError("Incomplete pose set")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.save(dict(data=data, source=source, config=cfg), OUTPUT / f"{source}.pt")
    print(source, count, flush=True)


def rotation(angle):
    """Rows are the local along and transverse unit vectors, positive clockwise."""
    c, s = angle.cos(), angle.sin()
    return torch.stack((c, s, -s, c), 1).view(-1, 2, 2)


def sample(patches, centers, size, basis):
    grid = (joint.grid(SIDE).flatten(1).T - 0.5) * FRACTION
    coords = grid @ basis * size[:, None, None] + centers[:, None]
    return F.grid_sample(
        patches.float() / 255, (coords * (2 / WINDOW) - 1).reshape(-1, SIDE, SIDE, 2), align_corners=False
    )


class LocalPalm(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(
            joint.conv(2, 16, 2),
            joint.conv(16, 24),
            joint.conv(24, 32, 2),
            joint.conv(32, 32),
            joint.conv(32, 48, 2),
            joint.conv(48, 48),
            nn.Flatten(),
        )
        self.out = nn.Sequential(nn.Linear(48 * 6 * 6, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 13))

    def forward(self, patch):
        out = self.out(self.detail(patch))
        return out[:, :2] * 0.01, out[:, 2:4], out[:, 4:].reshape(-1, 3, 3)


def local_axes(axes, basis):
    return torch.cat([axes[:, :, :2] @ basis.transpose(1, 2), axes[:, :, 2:]], 2)


def batch_loss(model, data, ids, aligned, noise):
    axes = data["axes"][ids]
    angle = torch.atan2(axes[:, 0, 1], axes[:, 0, 0])
    shift = noise[:, :2].clamp(-2.5, 2.5) * 0.005
    basis = rotation(angle + noise[:, 2] * 0.22 if aligned else torch.zeros_like(angle))
    size = data["size"][ids]
    center = data["grip"][ids] + shift * size[:, None]
    patch = sample(data["patches"][ids], center, size, basis)
    delta, direction, estimate = model(patch)
    truth = local_axes(axes, basis)
    target = truth[:, 0, :2]
    weight = (target.norm(dim=1) / 0.6).clamp(max=1)
    correction = (-shift[:, None] @ basis.transpose(1, 2)).squeeze(1)
    grip = F.smooth_l1_loss(delta * 100, correction * 100, beta=0.1)
    axis = F.smooth_l1_loss(direction, F.normalize(target, dim=1), beta=0.04, reduction="none").mean(1)
    orientation = F.smooth_l1_loss(estimate, truth, beta=0.08)
    return grip + 4 * (weight * axis).mean() + 2 * orientation


def fit(source, aligned, seed):
    cfg = joint.read(CONFIG)
    sources = ("base", "continuous") if source in ("large", "silhouette") else ("base",)
    parts = []
    for s in sources:
        saved = torch.load(OUTPUT / f"{s}.pt", weights_only=True, map_location="cpu")
        if saved["source"] != s or saved["config"] != cfg:
            raise ValueError("Stale crop cache")
        parts.append(saved["data"])
    data = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    if source == "silhouette":
        # Match image_channels for a uniform neutral gray of 153 on the same alpha.
        patches = data["patches"]
        patches[:, 0] = (patches[:, 1].int() * 153 // 255).byte()
    torch.manual_seed(seed)
    model = LocalPalm()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], eta_min=0.00005)
    for step in range(1, cfg["steps"] + 1):
        ids = torch.randint(len(data["axes"]), (cfg["batch"],))
        loss = batch_loss(model, data, ids, aligned, torch.randn(len(ids), 3))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 400 == 0 or step == 1:
            print(seed, source, aligned, step, float(loss.detach()), flush=True)
    mode = source if aligned else "screen"
    torch.save(dict(model=model.state_dict(), seed=seed, config=cfg, mode=mode), OUTPUT / f"{mode}-{seed}.pt")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("base", "continuous", "screen", "large", "silhouette"))
    parser.add_argument("--seed", type=int, choices=(42, 43))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.seed is None:
        if args.stage not in ("base", "continuous"):
            parser.error("Training requires --seed")
        prepare(args.stage)
    else:
        if args.stage == "continuous":
            parser.error("Use large to include continuous training")
        fit("base" if args.stage == "screen" else args.stage, args.stage != "screen", args.seed)
