"""Fit palm translation and rotation with different notions of pose similarity."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

import palm_residual as prior

OUTPUT = Path("runs/blender-palm-context")
CONFIG = Path("configs/blender-palm-context.json")
MODEL = OUTPUT / "context.pt"


def crop(alpha, center, span, side, direction):
    """Orient the crop along the estimated axis, padding outside the frame with transparency."""
    x, y = center
    c, s = direction * (span / side)
    affine = (c, -s, x - (c - s) * side / 2, s, c, y - (c + s) * side / 2)
    return (
        np.asarray(
            alpha.transform((side, side), Image.Transform.AFFINE, affine, Image.Resampling.BILINEAR)
        ).flatten()
        / 255
    )


def features(pose, grip, axis, image):
    base = prior.features(pose, grip, axis, image)
    alpha = image.getchannel("A")
    unit = np.asarray(pose[2:4]) / np.linalg.norm(pose[2:4])
    size = image.width
    # Cover the forearm even when the tight hand crop is entirely inside the silhouette.
    x, y = pose[:2]
    radius = size * 0.15
    if min(x, y, size - x, size - y) < -radius:
        return np.r_[base, np.zeros(468)]
    pad = int(np.ceil(2 * radius))
    box = (x + pad - radius, y + pad - radius, x + pad + radius, y + pad + radius)
    wide = ImageOps.expand(alpha, pad).resize((18, 18), Image.Resampling.BILINEAR, box=box)
    local = crop(alpha, pose[:2], size * 0.09, 24, unit).reshape(12, 2, 12, 2).mean((1, 3))
    return np.r_[base, np.asarray(wide).flatten() / (255 * 3), local.flatten() / 2]


BOUNDARIES = (0, 2, 4, 5, 7, 9, 11, 587, 731, 1055, 1199)
FIELDS = (
    "position",
    "angle",
    "length",
    "shape",
    "neutral_grip",
    "neutral_angle",
    "body",
    "hand",
    "forearm",
    "rotated",
)
HEADS = ("grip", "direction", "scale")


def distances(x, boundaries=BOUNDARIES):
    return torch.stack(
        [torch.cdist(x[:, i:j], x[:, i:j]).square() for i, j in zip(boundaries, boundaries[1:])]
    )


def unpack(params):
    return params[:, :-2].exp(), params[:, -2].exp(), params[:, -1].exp()


def optimize(x, y, labels, *, steps=100, shared=False, train_size=512, boundaries=BOUNDARIES):
    """Sample whole study holdouts. Optimize similarity on signed errors in held-out poses."""
    gen = torch.Generator().manual_seed(420)
    x = torch.as_tensor(x, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    groups = torch.as_tensor(labels)
    if len(torch.unique(groups)) < 2 or len(groups) != len(x) or len(y) != len(x):
        raise ValueError("Expected matching examples from at least two studies")
    if boundaries[-1] != x.shape[1] or tuple(boundaries[: len(BOUNDARIES)]) != BOUNDARIES:
        raise ValueError("Expected standard pose features followed by optional extra blocks")
    ds = distances(x, boundaries)
    initial = torch.tensor([1.0] * 8 + [0.5] * (len(boundaries) - 9) + [0.1, 0.7]).log()
    params = initial.repeat(1 if shared else 3, 1).requires_grad_()
    opt = torch.optim.Adam([params], lr=0.065)
    history = []
    folds = torch.unique(groups)
    for step in range(steps):
        test = groups == folds[step % len(folds)]
        train = torch.where(~test)[0]
        val = torch.where(test)[0]
        train = train[torch.randperm(len(train), generator=gen)[:train_size]]
        val = val[torch.randperm(len(val), generator=gen)[:192]]
        draws = torch.cat((train, val))
        d = ds[:, draws[:, None], train]
        scales, ridge, gain = unpack(params)
        kernel = (-0.5 * (scales.square() @ d.flatten(1))).exp().reshape(len(params), len(draws), len(train))
        system = kernel[:, : len(train)] + torch.eye(len(train)) * ridge[:, None, None]
        solved = torch.linalg.solve(system, y[train].expand(len(params), -1, -1))
        predicted = (kernel[:, len(train) :] @ solved) * gain[:, None, None]
        grip, angle, length = (predicted.expand(3, -1, -1) - y[val]).unbind(0)
        loss = (grip[:, :2].norm(dim=1) * 200 + angle[:, 2].abs() * 14 + length[:, 3].abs() * 15).mean()
        opt.zero_grad()
        (loss + 0.001 * (params - initial).square().sum()).backward()
        opt.step()
        with torch.no_grad():
            params[:, :-2].clamp_(-3, 1)
            params[:, -2].clamp_(-6, 0)
            params[:, -1].clamp_(-1.5, 0.25)
            if step >= int(steps * 0.7):
                history.append(params.detach().clone())
    return torch.stack(history).mean(0).double().numpy()


def expand(scales, boundaries=BOUNDARIES):
    return np.repeat(scales, np.diff(boundaries))


def fit(x, y, params, *, boundaries=BOUNDARIES):
    examples = torch.as_tensor(x, dtype=torch.float64)
    targets = torch.as_tensor(y, dtype=torch.float64)
    heads = []
    for row in params:
        factors = np.exp(row)
        weights = torch.tensor(expand(factors[:-2], boundaries))
        data = examples * weights
        gram = prior.kernel(data, data)
        gram.diagonal().add_(float(factors[-2]))
        coef = torch.cholesky_solve(targets, torch.linalg.cholesky(gram))
        heads.append((weights, coef * float(factors[-1])))
    return dict(examples=examples, heads=heads)


def predict(model, x):
    inputs = torch.as_tensor(x, dtype=torch.float64)
    outputs = [prior.kernel(inputs * w, model["examples"] * w) @ c for w, c in model["heads"]]
    if len(outputs) == 1:
        return outputs[0].numpy()
    return torch.cat((outputs[0][:, :2], outputs[1][:, 2:3], outputs[2][:, 3:]), dim=1).numpy()


def load(hashes):
    from measure_palm_anatomy import digest
    from palm_consensus import OUTPUT as consensus
    from train_joint_grip import read

    record = read(OUTPUT / "training.json")
    hashes[str(MODEL)] = digest(MODEL)
    if hashes[str(MODEL)] != record.pop("model"):
        raise ValueError("Changed context checkpoint")
    model = torch.load(MODEL, map_location="cpu", weights_only=True)
    if model["meta"] != record or record["selection"] != digest(consensus / "selection.json"):
        raise ValueError("Changed context policy")
    return model


def describe(poses, images, grip, axis):
    return np.stack([features(p, grip, axis, im) for p, im in zip(poses, images, strict=True)])
