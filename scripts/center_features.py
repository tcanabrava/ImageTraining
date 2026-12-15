"""Resample both native and encoder evidence around controlled offsets of the selected peak."""

import argparse
import math
from pathlib import Path

import torch

import palm_features as palm
import train_joint_grip as joint
import wrist_features as wrist

OUTPUT = Path("runs/blender-centers")
CONFIG = Path("configs/blender-centers.json")


def training_offsets(count, cfg, generator):
    # Draw once per distinct pose, shared between equipment designs and all seed combinations.
    angle = 2 * math.pi * torch.rand(count, len(cfg["radii"]), generator=generator)
    shifts = torch.stack([angle.cos(), angle.sin()], -1) * torch.tensor(cfg["radii"])[None, :, None]
    return torch.cat([torch.zeros(count, 1, 2), shifts, -shifts], 1)


def stress_offsets(count, radius):
    return torch.tensor([[0.0, 0.0], [radius, 0.0], [-radius, 0.0], [0.0, radius], [0.0, -radius]]).expand(
        count, -1, -1
    )


def distinct(dataset):
    return len({joint.base_path(dataset[0], r) for r, _ in dataset[-1]})


def prepare(encoder):
    cfg = joint.read(CONFIG)
    parent = joint.read(wrist.CONFIG)
    base = torch.load(wrist.OUTPUT / f"training-{encoder}.pt", weights_only=True, map_location="cpu")
    if base["seed"] != encoder or base["config"] != parent:
        raise ValueError("Unexpected wrist cache")
    gen = torch.Generator().manual_seed(cfg["offset_seed"])
    packs = []
    start = 0
    for dataset in (palm.cohort("train"), wrist.extra(parent)):
        n = distinct(dataset)
        offsets = training_offsets(n, cfg, gen)
        pack = palm.extract(dataset, encoder, True, offsets, 80)
        if pack["parent_sha256"] != base["parent_sha256"]:
            raise ValueError("Changed encoder")
        for key in ["native", "features", "centers"]:
            old = base["high" if key == "native" else key][start : start + n, 0]
            # Match the original three-thread cache before training with any shifts.
            torch.testing.assert_close(pack[key][:, 0], old, rtol=0, atol=0)
        packs.append(pack)
        start += n
        print(encoder, n, "matched", flush=True)
    index = torch.cat([packs[0]["index"], packs[1]["index"] + len(packs[0]["parent"])])
    torch.testing.assert_close(index, base["index"])
    shifted = {key: torch.cat([p[key] for p in packs]) for key in ["native", "centers", "features"]}
    shifted.update(config=cfg, parent_sha256=base["parent_sha256"])
    torch.save(shifted, OUTPUT / f"crops-{encoder}.pt")


def choose(indices, count, probability, generator):
    use = torch.rand(indices.shape, generator=generator) < probability
    which = torch.randint(1, count, indices.shape, generator=generator)
    return indices * count + use * which


def make_augment(data, cfg):
    pack = torch.load(OUTPUT / f"crops-{data['seed']}.pt", weights_only=True, map_location="cpu")
    return augment_from_pack(data, cfg, pack)


def augment_from_pack(data, cfg, pack):
    if pack["config"] != cfg or pack["parent_sha256"] != data["parent_sha256"]:
        raise ValueError("Unmatched crops")
    n, k = pack["centers"].shape[:2]
    packed = {key: pack[key].flatten(0, 1).unsqueeze(1) for key in ["native", "centers", "features"]}
    packed["parent"] = data["parent"].repeat_interleave(k, dim=0)
    if n != len(data["parent"]):
        raise ValueError("Missing crops")

    def for_order(order):
        gen = torch.Generator().manual_seed(cfg["offset_seed"] + order)

        def augment(inputs):
            # One shift per source image within a batch, including any repeated draws.
            choices = choose(torch.arange(n), k, cfg["shift_probability"], gen)
            return dict(inputs, **packed, index=choices[inputs["index"]])

        return augment

    return for_order


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=int, choices=joint.read(CONFIG)["seeds"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    prepare(args.encoder)
