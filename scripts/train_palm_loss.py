"""Reweight perpendicular errors or add silhouette overlap to the paired wrist objective."""

import argparse
from pathlib import Path

import torch

import palm_features as palm
from palm_masks import mask_loss
import train_joint_grip as joint
from train_wrist import optimize
import wrist_features as wrist

CONFIG = Path("configs/blender-palm-loss.json")
OUTPUT = Path("runs/blender-palm-loss")


def mask_term(data, cfg):
    masks = torch.load(palm.OUTPUT / "masks.pt", weights_only=True, map_location="cpu")
    dataset = palm.cohort("train")
    if masks["config"] != joint.read(palm.CONFIG) or masks["folders"] != [
        r["folder"] for r, _ in dataset[-1]
    ]:
        raise ValueError("Mask cohort changed")
    n = data["original"]
    torch.testing.assert_close(joint.labels(dataset), data["truth"][:n], rtol=0, atol=0)
    if len(masks["lookup"]) != n:
        raise ValueError("Missing mask indices")
    settings = {**masks["config"], **cfg}

    def term(step, pred, ids):
        if step <= cfg["mask_start"]:
            return 0
        # Additional wrist pairs have only joint labels.
        keep = ids < n
        return mask_loss(pred[keep], ids[keep], masks, settings)

    return term


def checkpoint(seed, name):
    return OUTPUT / f"{seed}-{name}.pt"


def fit(seed, name):
    cfg = joint.read(CONFIG)
    parent = joint.read(wrist.CONFIG)
    data = torch.load(wrist.OUTPUT / f"training-{seed}.pt", weights_only=True, map_location="cpu")
    if data["seed"] != seed or data["config"] != parent:
        raise ValueError("Wrist cache changed")
    weights = cfg["transverse"][name]
    model = optimize(
        data,
        seed,
        80,
        "paired",
        parent,
        seed,
        transverse_weights=weights,
        auxiliary=mask_term(data, cfg) if name == "mask" else None,
    )
    if name == "baseline":
        old = torch.load(wrist.OUTPUT / f"{seed}-paired-80.pt", weights_only=True, map_location="cpu")
        if old["parent_sha256"] != data["parent_sha256"] or any(
            not torch.equal(t, old["model"][k]) for k, t in model.state_dict().items()
        ):
            raise ValueError("Baseline failed to reproduce paired wrist weights")
    torch.save(
        dict(
            model=model.state_dict(),
            seed=seed,
            mode=name,
            config=cfg,
            wrist=parent,
            parent_sha256=data["parent_sha256"],
        ),
        checkpoint(seed, name),
    )
    print("Saved", checkpoint(seed, name), flush=True)


if __name__ == "__main__":
    cfg = joint.read(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=cfg["seeds"])
    parser.add_argument("modes", nargs="+", choices=cfg["transverse"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for name in args.modes:
        fit(args.seed, name)
