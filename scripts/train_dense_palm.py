"""Compare a spatial grip readout and a pooled MLP on matched wrist pairs."""

import argparse
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import train_joint_grip as joint
from train_palm import Palm
from train_wrist import optimize
import wrist_features as wrist

CONFIG = Path("configs/blender-palm-dense.json")
OUTPUT = Path("runs/blender-palm-dense")
DATASETS = ("original", "expanded")
HEADS = ("pooled", "spatial")


def readout(logits, offsets):
    prob = logits.flatten(1).softmax(-1)
    return prob @ offsets, prob


def distribution_loss(logits, offsets, relative, sigma):
    # A conditional Gaussian on the sampled grid. Do not label the border as a missing hand.
    valid = (relative.abs() <= offsets.abs().amax(0)).all(1)
    target = (-0.5 * ((relative[:, None] - offsets) / sigma).square().sum(2)).softmax(1)
    cost = F.kl_div(logits.flatten(1).log_softmax(1), target, reduction="none").sum(1)
    return (cost * valid).sum() / valid.sum().clamp_min(1)


class SpatialPalm(nn.Module):
    """Use a local probability map for position and pool features at that distribution for the axis."""

    def __init__(self, width, sigma, regress=False):
        super().__init__()
        self.sigma = sigma
        fraction = joint.read(joint.CONFIG)["patch_fraction"]
        self.register_buffer("offsets", (joint.grid(20).flatten(1).T - 0.5) * fraction)
        self.detail = nn.Sequential(
            joint.conv(2, 12, 2),
            joint.conv(12, 20, 2),
            joint.conv(20, 24),
            joint.conv(24, 24, dilation=2),
            joint.conv(24, 24, dilation=3),
        )
        self.context = nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.SiLU())
        self.prior = nn.Linear(96, 8)
        self.map = nn.Sequential(joint.conv(24 + 8 + 2, 24), nn.Conv2d(24, 1, 1))
        self.axis = nn.Sequential(
            nn.Linear(24 * 10 + 96, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 2)
        )
        nn.init.zeros_(self.axis[-1].bias)
        nn.init.normal_(self.axis[-1].weight, std=0.005)
        # Keep every shared layer and its initialization identical for the readout ablation.
        self.regression = nn.Linear(128, 2) if regress else None
        if regress:
            nn.init.zeros_(self.regression.bias)
            nn.init.normal_(self.regression.weight, std=0.005)

    def estimate(self, data, idx):
        ids = data["index"][idx]
        center = data["centers"][ids, 0]
        patch = self.detail(data["native"][ids, 0].float() / 255)
        context = self.context(data["features"][ids, 0])
        prior = self.prior(context)[:, :, None, None].expand(-1, -1, 20, 20)
        coords = self.offsets.T.reshape(1, 2, 20, 20).expand(len(ids), -1, -1, -1) * 10
        logits = self.map(torch.cat([patch, prior, coords], 1))
        delta, prob = readout(logits, self.offsets)
        grip = center + delta
        local = (patch.flatten(2) * prob[:, None]).sum(2)
        pooled = F.adaptive_avg_pool2d(patch, (3, 3)).flatten(1)
        hidden = self.axis[:-1](torch.cat([context, pooled, local], 1))
        correction = self.axis[-1](hidden)
        if self.regression is not None:
            grip = center + 0.05 * self.regression(hidden)
        parent = data["parent"][ids]
        axis = parent[:, 1] - parent[:, 0] + 0.12 * correction
        pred = torch.stack([grip, grip + axis * data["ratio"][idx, None]], 1)
        return pred, logits, center

    def training_prediction(self, data, idx, truth):
        pred, logits, center = self.estimate(data, idx)
        return pred, distribution_loss(logits, self.offsets, truth[:, 0] - center, self.sigma)

    def forward(self, data, idx, polar=False):
        if polar:
            raise ValueError("Spatial model uses Cartesian axes")
        return self.estimate(data, idx)[0]


def factory(head, cfg):
    if head == "pooled":
        return Palm
    if head not in ("spatial", "regressed"):
        raise ValueError("Unknown refiner")
    return partial(SpatialPalm, sigma=cfg["heatmap_sigma"], regress=head == "regressed")


def training(seed):
    base = torch.load(wrist.OUTPUT / f"training-{seed}.pt", weights_only=True, map_location="cpu")
    if base["seed"] != seed or base["config"] != joint.read(wrist.CONFIG):
        raise ValueError("Stale wrist cache")
    return base


def checkpoint(seed, head, source):
    return OUTPUT / f"{seed}-{head}-{source}.pt"


def fit(seed, head, source):
    cfg = joint.read(CONFIG)
    data = training(seed)
    if source != "original":
        from dense_palm_features import combine

        data = combine(data, source)
    settings = dict(data["config"])
    if source != "studio":
        settings.update(steps=cfg["steps"], pairs_per_batch=cfg["pairs_per_batch"])
    elif head != "pooled":
        raise ValueError("Studio is a matched 800-step lighting and framing control")
    model = optimize(
        data,
        seed,
        80,
        "paired",
        settings,
        seed,
        model_factory=factory(head, cfg),
        spatial_weight=cfg["heatmap_weight"] if head != "pooled" else 0,
    )
    torch.save(
        dict(
            model=model.state_dict(),
            seed=seed,
            head=head,
            source=source,
            config=cfg,
            wrist=data["config"],
            parent_sha256=data["parent_sha256"],
        ),
        checkpoint(seed, head, source),
    )
    print("Saved", checkpoint(seed, head, source), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=joint.read(CONFIG)["seeds"])
    parser.add_argument("head", choices=(*HEADS, "regressed"))
    parser.add_argument("source", choices=(*DATASETS, "studio"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    fit(args.seed, args.head, args.source)
