"""Estimate systematic errors of a flat palm fit from similar prior silhouettes."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

CONFIG = Path("configs/blender-palm-residual.json")
OUTPUT = Path("runs/blender-palm-residual")
MODEL = OUTPUT / "correction.pt"
GAIN = 0.7
RIDGE = 0.1


def features(pose, grip, axis, image):
    """Match poses across item lengths. Sample alpha at two scales in canvas coordinates."""
    p = np.asarray(pose, dtype=float)
    grip, axis = np.asarray(grip), np.asarray(axis)
    size = image.width
    length, neutral = np.linalg.norm(p[2:4]), np.linalg.norm(axis)
    if image.height != size or min(length, neutral) < 1e-6 or not np.isfinite(np.r_[p, grip, axis]).all():
        raise ValueError("Expected a square image and finite nondegenerate palm estimates")
    # Scales define the distance used by the Gaussian kernel.
    current = np.r_[
        p[:2] / (size * 0.09), p[2:4] / (length * 0.5), length / neutral / 0.24, p[4] / 10, abs(p[5]) / 8
    ]
    source = np.r_[grip / (size * 0.16), axis / (neutral * 0.36)]
    alpha = image.getchannel("A")
    body = np.asarray(alpha.resize((24, 24), Image.Resampling.BOX)).flatten()
    x, y = p[:2]
    r = size * 0.06
    if x < -r or x > size + r or y < -r or y > size + r:
        local = np.zeros(144)
    else:
        pad = int(np.ceil(2 * r))
        box = (x - r + pad, y - r + pad, x + r + pad, y + r + pad)
        crop = ImageOps.expand(alpha, pad).resize((12, 12), Image.Resampling.BILINEAR, box=box)
        local = np.asarray(crop).flatten()
    return np.r_[current, source, body / (255 * 2.5), local / (255 * 2)]


def error(pose, target, size):
    """Fractional displacement, shortest signed turn and log length ratio. Training only."""
    p = np.asarray(pose)
    d = np.asarray(target["axes"][0][:2])
    delta = (target["origin"][:2] - p[:2]) / size
    angle = np.arctan2(p[2] * d[1] - p[3] * d[0], p[2:4] @ d)
    scale = np.log(np.linalg.norm(d) / np.linalg.norm(p[2:4]))
    return np.r_[delta, angle, scale]


def kernel(x, y):
    return torch.exp(-0.5 * torch.cdist(x, y).square())


def train(x, y):
    x, y = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    gram = kernel(x, x)
    gram.diagonal().add_(RIDGE)
    coefficients = torch.cholesky_solve(y, torch.linalg.cholesky(gram))
    return dict(examples=x, coefficients=coefficients)


def predict(model, x):
    weights = kernel(torch.as_tensor(x, dtype=torch.float64), model["examples"])
    return GAIN * (weights @ model["coefficients"]).numpy()


def correct(poses, changes, size, *, turn=True, stretch=True):
    p = np.array(poses, dtype=float, copy=True)
    p[:, :2] += size * changes[:, :2]
    if turn:
        c, s = np.cos(changes[:, 2]), np.sin(changes[:, 2])
        x, y = p[:, 2:4].T.copy()
        p[:, 2], p[:, 3] = x * c - y * s, x * s + y * c
    if stretch:
        p[:, 2:4] *= np.exp(changes[:, 3:4])
    return p


def corrections(model, poses, images, grip, axis):
    return predict(
        model, np.stack([features(p, grip, axis, im) for p, im in zip(poses, images, strict=True)])
    )


def load(hashes):
    from measure_palm_anatomy import digest
    from palm_consensus import OUTPUT as consensus
    from train_joint_grip import read

    record = read(OUTPUT / "training.json")
    hashes[str(MODEL)] = digest(MODEL)
    if hashes[str(MODEL)] != record.pop("model"):
        raise ValueError("Changed correction checkpoint")
    model = torch.load(MODEL, map_location="cpu", weights_only=True)
    if (
        model["meta"] != record
        or record["gain"] != GAIN
        or record["ridge"] != RIDGE
        or record["selection"] != digest(consensus / "selection.json")
    ):
        raise ValueError("Changed correction policy")
    return model
