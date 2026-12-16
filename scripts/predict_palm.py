"""Predict right-palm attachment coordinates from clean RGBA frames and two neutral marks."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from equipment_fitter.data import save_json
from measure_dense_palm import trained
from palm_sampling import extract
from train_attachment_shortlists import SIZE
import train_dense_palm as dense
import train_joint_grip as joint


def inputs(reference, frames, grip, endpoint):
    guide = np.asarray([grip, endpoint], dtype=float)
    if guide.shape != (2, 2) or not np.isfinite(guide).all() or np.linalg.norm(guide[1] - guide[0]) < 0.5:
        raise ValueError("Supply two distinct, finite reference marks in pixels")
    images = {}
    pairs = []
    ref = dict(folder="reference/item", parts=[dict(origin=guide[0], axes=[guide[1] - guide[0]])])
    root = Path(".")
    for i, path in enumerate([reference, *frames]):
        art = joint.image(path)
        if i == 0:
            size = art.width
        if art.size != (size, size):
            raise ValueError("All frames must use the same square canvas")
        frame = ref if i == 0 else dict(folder=f"target-{i}/item")
        tile = art.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        images[joint.base_path(root, frame)] = (
            torch.from_numpy(joint.image_channels(art)),
            torch.from_numpy(joint.image_channels(tile)),
        )
        if i:
            pairs.append((frame, ref))
    if not pairs:
        raise ValueError("No target frames")
    # Camera metadata never enters the native prediction path.
    return (root, size, None, pairs), images


@torch.no_grad()
def predict(reference, frames, grip, endpoint, method, seed):
    dataset, images = inputs(reference, frames, grip, endpoint)
    # Fixed tensor sizes avoid changing 8-bit crop rounding for a short final batch.
    root, _, _, pairs = dataset
    last, ref = pairs[-1]
    for i in range(-len(pairs) % joint.EXTRACT_BATCH):
        pad = dict(folder=f"pad-{i}/item")
        images[joint.base_path(root, pad)] = images[joint.base_path(root, last)]
        pairs.append((pad, ref))
    pack = extract(dataset, seed, images)
    hashes = {}
    model = trained(method, pack, seed, hashes)
    points = model(pack, slice(None), False)[: len(frames)] * dataset[1]
    result = []
    for path, (origin, end) in zip(frames, points, strict=True):
        axis = end - origin
        length = axis.norm()
        if not torch.isfinite(length) or length < 1e-6:
            raise ValueError(f"Degenerate prediction for {path}")
        result.append(
            dict(
                frame=str(path),
                grip=origin.tolist(),
                endpoint=end.tolist(),
                direction=(axis / length).tolist(),
                length_px=float(length),
            )
        )
    return dict(
        reference=str(reference),
        reference_grip=grip,
        reference_endpoint=endpoint,
        size=dataset[1],
        method=method,
        seed=seed,
        encoder_sha256=pack["parent_sha256"],
        checkpoints=hashes,
        frames=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Clean neutral body")
    parser.add_argument("--grip", type=float, nargs=2, metavar=("X", "Y"), required=True)
    parser.add_argument("--endpoint", type=float, nargs=2, metavar=("X", "Y"), required=True)
    parser.add_argument("--model", choices=("spatial_original", "spatial_expanded"), required=True)
    parser.add_argument("--seed", type=int, choices=joint.read(dense.CONFIG)["seeds"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("frames", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    result = predict(args.reference, args.frames, args.grip, args.endpoint, args.model, args.seed)
    save_json(args.output, result)
