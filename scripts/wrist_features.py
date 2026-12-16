"""Build matched right-palm crop inputs and validate the wrist-only training groups."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

import palm_features as palm
import train_joint_grip as joint
from train_palm import read_pack

OUTPUT = Path("runs/blender-wrist")
CONFIG = Path("configs/blender-wrist.json")


def extra(cfg, output=OUTPUT, dimensions=(384, 2.85)):
    root = output / "extra"
    rows = []
    for i in range(8):
        doc = joint.read(root / f"train-{i:02}" / "frames.json")
        if doc["config"] != cfg or (doc["size"], doc["ortho_scale"]) != dimensions:
            raise ValueError("Unexpected wrist rendering configuration")
        rows.extend(doc["frames"])
    refs = joint.reference_banks(rows)
    pairs = [(r, joint.neutral_reference(refs[joint.match_key(r)])) for r in rows if not r["reference"]]
    return root, *dimensions, pairs


def paired_rows(pairs, phases):
    groups = defaultdict(list)
    for i, (r, _) in enumerate(pairs):
        groups[r["body"], r["view"], r["clip"], r["name"]].append(i)
    result = []
    for ids in groups.values():
        ids.sort(key=lambda i: pairs[i][0]["phase"])
        if [pairs[i][0]["phase"] for i in ids] != list(range(phases)):
            raise ValueError("Missing or repeated twist phase")
        if any(pairs[i][0]["landmarks"][:3] != pairs[ids[0]][0]["landmarks"][:3] for i in ids):
            raise ValueError("Arm moved in training sweep")
        result.extend((a, b) for i, a in enumerate(ids) for b in ids[i + 1 :])
    return torch.tensor(result, dtype=torch.long)


def recrop(dataset, data, side):
    """Sample the original pixels directly at exactly the same grip centers."""
    root, _, _, pairs = dataset
    paths = {}
    for i, (row, _) in zip(data["index"].tolist(), pairs, strict=True):
        path = joint.base_path(root, row)
        if paths.setdefault(i, path) != path:
            raise ValueError("Inconsistent body path")
    centers = data["centers"]
    if set(paths) != set(range(len(centers))):
        raise ValueError("Unmatched input center")
    fraction = joint.read(joint.CONFIG)["patch_fraction"]
    batches = []
    for start in range(0, len(centers), 24):
        crop_centers = centers[start : start + 24]
        images = torch.stack(
            [
                torch.from_numpy(joint.image_channels(joint.image(paths[i])))
                for i in range(start, start + len(crop_centers))
            ]
        )
        patches = joint.crops(images.float() / 255, crop_centers, side, fraction)
        batches.append((255 * patches).round().byte())
    return torch.cat(batches)


def prepare(seed):
    cfg = joint.read(CONFIG)
    original = palm.cohort("train")
    folders = [r["folder"] for r, _ in original[-1]]
    base = read_pack("train", seed, True, folders, joint.read(palm.CONFIG))
    high = recrop(original, base, 80)
    print(seed, "original", len(high), flush=True)
    added = extra(cfg)
    sweeps = paired_rows(added[-1], len(cfg["train_twists"]))
    if len(added[-1]) != 8 * 3 * cfg["arm_count"] * len(cfg["train_twists"]) * 2:
        raise ValueError("Unexpected cohort size")
    aug = palm.extract(added, seed, True)
    if aug["parent_sha256"] != base["parent_sha256"]:
        raise ValueError("Encoder changed")
    for dataset, data in [(original, base), (added, aug)]:
        check = recrop(
            (*dataset[:3], dataset[-1][:2]), dict(index=data["index"][:2], centers=data["centers"][:1]), 40
        )
        torch.testing.assert_close(check, data["native"][:1], rtol=0, atol=0)
    full = {k: torch.cat([base[k], aug[k]]) for k in ("parent", "features", "centers", "native", "ratio")}
    full.update(
        index=torch.cat([base["index"], aug["index"] + len(base["parent"])]),
        high=torch.cat([high, recrop(added, aug, 80)]),
        truth=torch.cat([joint.labels(original), joint.labels(added)]),
        sweeps=sweeps + len(folders),
        original=len(folders),
        parent_sha256=base["parent_sha256"],
        config=cfg,
        seed=seed,
    )
    torch.save(full, OUTPUT / f"training-{seed}.pt")
    print(seed, "added", len(aug["parent"]), "possible pairs", len(sweeps), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=joint.read(CONFIG)["seeds"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    prepare(args.seed)
