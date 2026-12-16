"""Prepare the same peak with item-specific or canonical right-palm reference markers."""

import argparse
from pathlib import Path

import numpy as np
import torch

import train_joint_grip as joint

OUTPUT = Path("runs/blender-palm")
CONFIG = Path("configs/blender-palm.json")


def cohort(split):
    root, size, scale, pairs = joint.cohort(split, joint.read(joint.CONFIG))
    return root, size, scale, [(r, ref) for r, ref in pairs if r["category"] in ("sword", "axe")]


def canonical(guide, size, length):
    """Keep the neutral grip and projected direction. Only use 2D reference marks."""
    axis = np.asarray(guide["axes"][0][:2])
    norm = np.linalg.norm(axis)
    if norm < 0.5:
        raise ValueError("Degenerate reference axis")
    # Discard subpixel export noise so aligned designs share the same features.
    unit = np.round(axis / norm, 4)
    marker = unit / np.linalg.norm(unit) * (size * length)
    return dict(origin=guide["origin"], axes=[marker.tolist()]), float(norm / (size * length))


def extract(dataset, seed, shared, peak_offsets=None, side=None, *, checkpoint=None, images=None):
    cfg = joint.read(CONFIG)
    root, size, scale, pairs = dataset
    rows = []
    scales = []
    folders = []
    seen = {}
    indices = []
    for row, ref in pairs:
        ratio = 1.0
        folders.append(row["folder"])
        if shared:
            guide, ratio = canonical(ref["parts"][0], size, cfg["canonical_length"])
            ref = dict(ref, parts=[guide])
            # Use one existing code on the frozen encoder for both right-hand designs.
            row = dict(row, category="sword")
        key = (
            joint.base_path(root, row),
            joint.base_path(root, ref),
            row["category"],
            tuple(joint.points(ref["parts"][0], size).flatten()),
        )
        if key not in seen:
            seen[key] = len(rows)
            rows.append((row, ref))
        indices.append(seen[key])
        scales.append(ratio)
    if shared and len(rows) != len({joint.base_path(root, r) for r, _ in pairs}):
        raise ValueError("Inconsistent palm references")
    model, digest = joint.load_parent(seed, checkpoint)
    settings = joint.read(joint.CONFIG)
    if side is not None:
        settings["patch_side"] = side
    if peak_offsets is not None and len(peak_offsets) != len(rows):
        raise ValueError("Provide offsets for each distinct reference and pose")
    pack = joint.extract(model, (root, size, scale, rows), settings, peak_offsets, images=images)
    data = {
        k: pack[k][:, 1:2].clone() if peak_offsets is None else pack[k]
        for k in ("native", "features", "centers")
    }
    data.update(
        parent=pack["parent"],
        index=torch.tensor(indices),
        ratio=torch.tensor(scales),
        folders=folders,
        config=cfg,
        seed=seed,
        shared=shared,
        parent_sha256=digest,
    )
    return data


def prepare(split, seed, shared):
    data = extract(cohort(split), seed, shared)
    name = "shared" if shared else "item"
    torch.save(data, OUTPUT / f"{split}-{name}-{seed}.pt")
    print(split, name, seed, len(data["parent"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=joint.read(CONFIG)["seeds"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for shared in (True, False):
        for split in ("train", "validation", "test"):
            prepare(split, args.seed, shared)
