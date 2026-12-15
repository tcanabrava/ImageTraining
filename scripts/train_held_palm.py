"""Fit palm refiners on natural errors from frozen encoders with known body splits."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch

import center_features as centers
import crossfit_attachments as folds
import palm_features as palm
import train_joint_grip as joint
from train_wrist import optimize
import wrist_features as wrist

CONFIG = Path("configs/blender-held-palm.json")
OUTPUT = Path("runs/blender-held-palm")
MODES = ("seen", "held", "mixed")


def encoder(fold, seed):
    folder = folds.OUTPUT / f"fold-{fold}-{seed}"
    split = joint.read(folder / "training.json")
    groups = joint.read(folds.CONFIG)["held_bodies"]
    if (split["seed"], split["held"], split["train"]) != (seed, groups[fold], groups[1 - fold]):
        raise ValueError("Unexpected encoder training split")
    path = folder / "axis/attachment.pt"
    previous = torch.load(folder / "native.pt", weights_only=True, map_location="cpu")
    if previous["parent_sha256"] != sha256(path.read_bytes()).hexdigest():
        raise ValueError("Fold encoder changed")
    return path, groups[fold]


def extract(dataset, seed, path):
    return palm.extract(
        dataset, seed, True, torch.zeros(centers.distinct(dataset), 1, 2), 80, checkpoint=path
    )


def training(fold, seed, cfg, shifts):
    path, held = encoder(fold, seed)
    original, extra = palm.cohort("train"), wrist.extra(cfg)
    groups = joint.read(folds.CONFIG)["held_bodies"]
    if shifts:
        generator = torch.Generator().manual_seed(shifts["offset_seed"])
    packs = []
    flags = []
    for dataset in (original, extra):
        seen = folds.partition(dataset[-1], groups, fold)
        if 2 * len(seen) != len(dataset[-1]):
            raise ValueError("Unbalanced body split")
        flags.extend(r["body"] in held for r, _ in dataset[-1])
        if shifts:
            offsets = centers.training_offsets(centers.distinct(dataset), shifts, generator)
            packs.append(palm.extract(dataset, seed, True, offsets, 80, checkpoint=path))
        else:
            packs.append(extract(dataset, seed, path))
        print(fold, seed, "poses", len(packs[-1]["parent"]), flush=True)
    base, added = packs
    if base["parent_sha256"] != added["parent_sha256"]:
        raise ValueError("Encoder changed between cohorts")
    count = len(base["index"])
    data = {k: torch.cat([p[k] for p in packs]) for k in ("parent", "features", "centers", "ratio")}
    data.update(
        high=torch.cat([p["native"] for p in packs]),
        index=torch.cat([base["index"], added["index"] + len(base["parent"])]),
        truth=torch.cat([joint.labels(original), joint.labels(extra)]),
        original=count,
        sweeps=wrist.paired_rows(extra[-1], len(cfg["train_twists"])) + count,
        parent_sha256=base["parent_sha256"],
    )
    augment = None
    if shifts:
        pack = dict(
            native=data["high"],
            centers=data["centers"],
            features=data["features"],
            parent_sha256=data["parent_sha256"],
            config=shifts,
        )
        augment = centers.augment_from_pack(data, shifts, pack)(seed)
        for key in ("high", "centers", "features"):
            data[key] = data[key][:, :1]
    return data, torch.tensor(flags), augment


def subset(data, keep):
    """Filter design rows and remap pairs. The pose index still points into the same feature bank."""
    selected = keep.nonzero().flatten()
    lookup = torch.full((len(keep),), -1)
    lookup[selected] = torch.arange(len(selected))
    pairs = lookup[data["sweeps"]]
    if ((pairs[:, 0] < 0) != (pairs[:, 1] < 0)).any():
        raise ValueError("Body split cuts a wrist pair")
    result = dict(data, original=int(keep[: data["original"]].sum()), sweeps=pairs[pairs[:, 0] >= 0])
    for key in ("index", "truth", "ratio"):
        result[key] = data[key][selected]
    return result


def fit(fold, seed, shift):
    cfg = joint.read(wrist.CONFIG)
    shifts = joint.read(centers.CONFIG) if shift else None
    data, held, augment = training(fold, seed, cfg, shifts)
    for mode in ("shift",) if shift else MODES:
        sample = data if mode == "mixed" else subset(data, held if mode == "held" else ~held)
        peak = sample["centers"][sample["index"], 0]
        errors = (peak - sample["truth"][:, 0]).norm(dim=1)
        n = sample["original"]
        stats = dict(
            original=n,
            extra=len(errors) - n,
            pairs=len(sample["sweeps"]),
            original_px=float(errors[:n].mean() * 384),
            extra_px=float(errors[n:].mean() * 384),
            large=int((errors >= 0.05).sum()),
        )
        print(fold, seed, mode, stats, flush=True)
        model = optimize(sample, seed, 80, "paired", cfg, seed, augment)
        torch.save(
            dict(
                model=model.state_dict(),
                seed=seed,
                fold=fold,
                mode=mode,
                config=cfg,
                stats=stats,
                **({"shifts": shifts} if shift else {}),
                parent_sha256=data["parent_sha256"],
            ),
            OUTPUT / f"{fold}-{seed}-{mode}.pt",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=(0, 1))
    parser.add_argument("seed", type=int, choices=joint.read(CONFIG)["seeds"])
    parser.add_argument(
        "--shift", action="store_true", help="Train the artificial-shift control on seen bodies."
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    fit(args.fold, args.seed, args.shift)
