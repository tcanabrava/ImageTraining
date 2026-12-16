"""Fit a neutral RGBA layer to clean body frames using two marks and local palm predictions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_palm_anatomy import digest
from palm_projection import OUTPUT, CONFIG
from predict_palm import predict
from refine_palm import load_local, projected_guide, refine, two_mark_pose, two_mark_source
import train_joint_grip as joint


def export_layer(output, index, layer, source, img, category, frame, params, direction):
    raw = banks.affine_fit(layer, source, projected_guide(params))
    visible = banks.apply_visibility(
        banks.visibility, img, raw, category, banks.CPU, banks.thresholds[category]["threshold"]
    )
    path = output / f"{index:05}.png"
    visible.save(path)
    return dict(
        frame=str(frame),
        layer=path.name,
        grip=params[:2],
        direction=direction.tolist(),
        endpoint=np.add(params[:2], params[2:4]).tolist(),
        length_px=float(np.linalg.norm(params[2:4])),
        transform=params,
    )


@torch.inference_mode()
def fit(reference, art, frames, grip, endpoint, category, seed, output):
    policy = joint.read(OUTPUT / "selection.json")
    method = policy["automatic"]
    if policy["config"] != joint.read(CONFIG) or method not in ("marks", "relative"):
        raise ValueError("Invalid projection policy")
    initial = predict(reference, frames, grip, endpoint, "spatial_expanded", seed)
    hashes = initial["checkpoints"]
    hashes[str(joint.PARENT / f"seed-{seed}" / "attachment.pt")] = initial["encoder_sha256"]
    hashes[str(banks.BASELINE)] = digest(banks.BASELINE)
    model = load_local("large", seed, hashes)
    if any(policy["hashes"][key] != sha for key, sha in hashes.items()):
        raise ValueError("A selected checkpoint changed")
    neutral = joint.image(reference)
    layer = joint.image(art)
    if layer.size != neutral.size:
        raise ValueError("Artwork and neutral body must use the same canvas")
    axis = np.subtract(endpoint, grip)
    source = two_mark_source(dict(origin=grip, axes=[axis]))
    _, _, base = refine(model, [neutral], [[*grip, *axis]])
    banks.initialize()
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for start in range(0, len(frames), 48):
        batch = initial["frames"][start : start + 48]
        images = [joint.image(p["frame"]) for p in batch]
        poses = [[*p["grip"], *np.subtract(p["endpoint"], p["grip"])] for p in batch]
        local = refine(model, images, poses)
        for img, row, p, (g, u, a) in zip(images, batch, poses, zip(*local, strict=True), strict=True):
            params = two_mark_pose(p, g, u, a, base[0], axis, method == "relative")
            results.append(
                export_layer(output, len(results), layer, source, img, category, row["frame"], params, u)
            )
    result = dict(
        reference=str(reference),
        art=str(art),
        reference_grip=grip,
        reference_endpoint=endpoint,
        seed=seed,
        method=method,
        category=category,
        checkpoints=hashes,
        frames=results,
    )
    save_json(output / "placements.json", result)
    return result


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--reference", type=Path, required=True, help="Neutral clean RGBA body")
    parser.add_argument("--art", type=Path, required=True, help="Aligned neutral unoccluded RGBA layer")
    parser.add_argument("--grip", type=float, nargs=2, required=True, metavar=("X", "Y"))
    parser.add_argument("--endpoint", type=float, nargs=2, required=True, metavar=("X", "Y"))
    parser.add_argument("--category", choices=("sword", "axe"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("frames", nargs="+", type=Path)
    return parser


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    fit(**vars(args))
