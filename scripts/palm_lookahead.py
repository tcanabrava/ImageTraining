"""Combine two directional palm corrections for one uninterrupted flat clip."""

from pathlib import Path
import numpy as np
import torch

from measure_palm_anatomy import digest
from measure_restart import bounded
from palm_coast import coast
from palm_consensus import Trust, support
import palm_history as history
from palm_residual import correct
from train_joint_grip import read
import train_wristpair as pair

OUTPUT = Path("runs/blender-palm-lookahead")
CONFIG = Path("configs/blender-palm-lookahead.json")
MODEL = OUTPUT / "fusion.pt"


def load(hashes):
    record = read(OUTPUT / "training.json")
    hashes[str(MODEL)] = digest(MODEL)
    if hashes[str(MODEL)] != record.pop("model") or record["paired"] != digest(pair.MODEL):
        raise ValueError("Changed fusion checkpoint or directional model")
    saved = torch.load(MODEL, map_location="cpu", weights_only=True)
    if saved["meta"] != record:
        raise ValueError("Inconsistent fusion checkpoint")
    net = Trust(record["width"], 3)
    net.load_state_dict(saved["state"])
    return net.eval()


def directional(direct, images, risk, grip, axis, models):
    base = bounded(direct, images)
    capped = coast(direct, base, images, risk, [slice(None)], cap=True)
    features = history.describe(capped, images, grip, axis)
    delta = history.predict(models, "paired", features)
    return correct(capped, delta, images[0].width), np.any(capped != direct, axis=1)


def geometry(p, size):
    length = np.linalg.norm(p[:, 2:4], axis=1, keepdims=True)
    if np.min(length) <= 0:
        raise ValueError("Degenerate direction")
    return p[:, :2] / size, p[:, 2:4] / length, length


def evidence(p, other, images, risk):
    """Features for one direction. No frame number, filename or rig labels."""
    size = images[0].width
    xy, unit, length = geometry(p, size)
    alt, other_unit, other_length = geometry(other, size)
    coverage = np.stack([support(im, row[None, :2])[0] for im, row in zip(images, p, strict=True)])
    time = np.arange(len(p))
    features = [
        np.asarray(risk),
        coverage,
        np.linalg.norm(xy - alt, axis=1) * 50,
        np.linalg.norm(unit - other_unit, axis=1) * 5,
        np.abs(np.log(length / other_length)) * 5,
    ]
    for lag in (1, 2, 3):
        prev = np.maximum(0, time - lag)
        step = xy - xy[prev]
        features.extend([time >= lag, coverage[prev], risk[prev], step * 8, (unit - unit[prev]) * 2])
    return np.column_stack(features)


def candidates(direct, images, risk, grip, axis, models):
    """The upstream tracker already uses both sides. Run every directional stage both ways."""
    risk = np.asarray(risk)
    f, af = directional(direct, images, risk, grip, axis, models)
    rev, ar = directional(direct[::-1], images[::-1], risk[::-1], grip, axis, models)
    b = rev[::-1]
    x = np.stack(
        (evidence(f, b, images, risk), evidence(rev, f[::-1], images[::-1], risk[::-1])[::-1]), axis=1
    )
    return f, b, x, af | ar[::-1]


def blend(f, b, weights):
    """Interpolate grip, shortest signed turn and log length at separate rates."""
    wf = weights[:, :1]
    result = wf * f + (1 - wf) * b
    _, u, a = geometry(f, 1)
    _, v, d = geometry(b, 1)
    angle = np.arctan2(v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0], (v * u).sum(1)) * weights[:, 1]
    c, s = np.cos(angle), np.sin(angle)
    unit = np.column_stack((c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]))
    result[:, 2:4] = unit * d * np.exp(np.log(a / d) * weights[:, 2:])
    return result


@torch.inference_mode()
def predict(net, f, b, x):
    w = net(torch.as_tensor(x, dtype=torch.float32)).double().softmax(1)[:, 0].numpy()
    return blend(f, b, w), w
