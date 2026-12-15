"""Differentiable counterpart of correct_guide + affine_fit for right-palm training."""

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

import measure_orientation_banks as banks
from measure_mpfb_equipment_variations import project_basis
from palm_features import CONFIG, OUTPUT, cohort
from train_mpfb_weapon_guides import grid


@torch.inference_mode()
def prepare():
    from scipy.ndimage import distance_transform_edt

    cfg = banks.read(CONFIG)
    side = cfg["mask_side"]
    root, size, scale, pairs = cohort("train")
    banks.initialize()
    sources = {}
    records = []
    lookup = []
    for row, ref in pairs:
        if row["clip"] == "geometry":
            lookup.append(-1)
            continue
        lookup.append(len(records))
        path = root / ref["folder"] / "unoccluded.png"
        if path not in sources:
            sources[path] = torch.from_numpy(np.array(banks.image(path).getchannel("A")))
        (prior,) = banks.target_guides(banks.placement, root, row, ref, size, scale, banks.CPU)
        source = ref["parts"][0]
        alpha = banks.image(root / row["folder"] / "unoccluded.png").getchannel("A")
        target = np.array(alpha.resize((side, side), Image.Resampling.BOX))
        if not (target >= 128).any():
            raise ValueError(f"Empty training mask {row['folder']}")
        distance = distance_transform_edt(target < 128) / side
        records.append(
            dict(
                target=target,
                distance=distance.astype(np.float32),
                source=list(sources).index(path),
                origin=np.array(source["origin"][:2]) / size,
                basis=project_basis(source) / size,
                prior=project_basis(prior) / size,
            )
        )
    data = {k: torch.from_numpy(np.stack([r[k] for r in records])) for k in records[0]}
    data.update(
        lookup=torch.tensor(lookup),
        art=torch.stack(list(sources.values())),
        size=size,
        folders=[r["folder"] for r, _ in pairs],
        config=cfg,
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.save(data, OUTPUT / "masks.pt")
    print("labeled palm renders", len(records))


def frame(unit):
    return torch.stack([unit, torch.stack([-unit[:, 1], unit[:, 0]], 1)], 2)


def corrected_basis(prior, axis, size):
    # The correction rotates the prior's side vector, scaling only its axial component.
    old = prior[:, :, 0]
    first = old.norm(dim=-1)
    last = axis.norm(dim=-1)
    ratio = (last / first.clamp_min(1e-8)).clamp(0.2, 5.0)
    transform = (
        frame(F.normalize(axis, dim=1)) * torch.stack([ratio, torch.ones_like(ratio)], 1)[:, None]
    ) @ frame(F.normalize(old, dim=1)).transpose(1, 2)
    valid = (torch.minimum(first, last) * size > 0.5)[:, None, None]
    return torch.where(valid, transform @ prior, prior)


def warp(art, origin, source_basis, target_basis, grip, side):
    matrix = source_basis @ torch.linalg.inv(target_basis)
    offset = origin - (matrix @ grip[:, :, None]).squeeze(2)
    positions = matrix @ grid(side).flatten(1) + offset[:, :, None]
    sampling = positions.transpose(1, 2).reshape(-1, side, side, 2)
    return F.grid_sample(art[:, None], 2 * sampling - 1, align_corners=False)[:, 0]


def mask_loss(points, indices, data, cfg):
    ids = data["lookup"][indices]
    keep = ids >= 0
    if not keep.any():
        return points.sum() * 0
    ids = ids[keep]
    grip, end = points[keep].unbind(1)
    basis = corrected_basis(data["prior"][ids].float(), end - grip, data["size"])
    art = data["art"][data["source"][ids]].float() / 255
    pred = warp(art, data["origin"][ids].float(), data["basis"][ids].float(), basis, grip, cfg["mask_side"])
    truth = data["target"][ids].float() / 255
    intersection = (pred * truth).sum((1, 2))
    area = pred.sum((1, 2))
    iou = intersection / (area + truth.sum((1, 2)) - intersection).clamp_min(1e-6)
    distance = (pred * data["distance"][ids]).sum((1, 2)) / area.clamp_min(1)
    return cfg["mask_weight"] * (1 - iou).mean() + cfg["distance_weight"] * distance.mean()


if __name__ == "__main__":
    prepare()
