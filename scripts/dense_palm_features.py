"""Build independent training-only caches for matched and expanded wrist sweeps."""

import argparse

import torch

from center_features import distinct
import palm_features as palm
import train_dense_palm as dense
import train_joint_grip as joint
import train_palm_loss as loss
import wrist_features as wrist

POSE_KEYS = ("high", "features", "centers", "parent")


def prepare(seed, source):
    studio = source == "studio"
    cfg = joint.read(wrist.CONFIG if studio else dense.CONFIG)
    dataset = wrist.extra(cfg, loss.OUTPUT if studio else dense.OUTPUT, (576, 2.64))
    count = 8 * 3 * cfg["arm_count"] * len(cfg["train_twists"])
    if distinct(dataset) != count or len(dataset[-1]) != 2 * count:
        raise ValueError("Incomplete rendered wrist set")
    pack = palm.extract(dataset, seed, True, torch.zeros(count, 1, 2), 80)
    if studio:
        previous = wrist.extra(cfg)
        if pack["folders"] != [r["folder"] for r, _ in previous[-1]]:
            raise ValueError("Unmatched wrist poses")
        # Same world poses and camera extrinsics, only zoom differs in the projection.
        original = (joint.labels(previous) - 0.5) * previous[2]
        current = (joint.labels(dataset) - 0.5) * dataset[2]
        torch.testing.assert_close(original, current, atol=2e-5, rtol=0)
    pack["high"] = pack.pop("native")
    pack.update(
        truth=joint.labels(dataset),
        sweeps=wrist.paired_rows(dataset[-1], len(cfg["train_twists"])),
        protocol=cfg,
    )
    torch.save(pack, dense.OUTPUT / f"{source}-{seed}.pt")
    print(source, seed, count, "poses", len(pack["sweeps"]), "pairs", flush=True)


def merge(base, added, replace):
    # Indices into clean-pose tensors and design rows have different offsets.
    n = base["original"] if replace else len(base["truth"])
    m = int(base["index"][:n].max()) + 1
    if replace and (base["index"][n:] < m).any():
        raise ValueError("Wrist poses share rows with original training")
    data = {k: torch.cat([base[k][:m], added[k]]) for k in POSE_KEYS}
    for k in ("ratio", "truth"):
        data[k] = torch.cat([base[k][:n], added[k]])
    data["index"] = torch.cat([base["index"][:n], added["index"] + m])
    pairs = added["sweeps"] + n
    data["sweeps"] = pairs if replace else torch.cat([base["sweeps"], pairs])
    for key in ("seed", "config", "original", "parent_sha256"):
        data[key] = base[key]
    return data


def combine(base, source):
    seed = base["seed"]
    pack = torch.load(dense.OUTPUT / f"{source}-{seed}.pt", weights_only=True, map_location="cpu")
    studio = source == "studio"
    cfg = joint.read(wrist.CONFIG if studio else dense.CONFIG)
    if (pack["parent_sha256"], pack["seed"], pack["protocol"]) != (base["parent_sha256"], seed, cfg):
        raise ValueError("Unexpected extra features")
    data = merge(base, pack, studio)
    if studio and any(not torch.equal(data[k], base[k]) for k in ("index", "sweeps")):
        raise ValueError("Wrist draws changed")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=joint.read(dense.CONFIG)["seeds"])
    parser.add_argument("source", choices=("studio", "expanded"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    prepare(args.seed, args.source)
