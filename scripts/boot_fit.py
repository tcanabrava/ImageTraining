"""Calibrate projected knees and ankles from bare body outlines, then map each boot separately."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist

from garment_skeleton import fit, rig, skin

ROOT = Path("runs/mpfb-clothes-expanded")


def _patch(a, center):
    yy, xx = np.mgrid[-11:10, -10:11]
    return map_coordinates(
        a, [yy + center[1] - 0.5, xx + center[0] - 0.5], order=1, mode="grid-constant"
    ).ravel()


def features(source, target, q, p, side):
    """Describe the two local outlines and the initial estimated leg motion."""
    i = 12 + side
    return np.r_[
        _patch(source, q[i]),
        _patch(target, p[i]),
        0.35 * (p[10 + side : 16 : 2] - q[10 + side : 16 : 2]).ravel(),
        0.7 * (q[i + 2] - q[i]),
    ]


def _kernel(a, b):
    return np.exp(-cdist(a, b, "sqeuclidean") / 50)


def examples(root):
    """Use only the original training bodies, their neutral references and training poses."""

    def load(folder):
        with Image.open(folder / "base.png") as im:
            alpha = np.asarray(im.getchannel("A"), dtype=float) / 255
        return alpha, rig(json.loads((folder / "joints.json").read_text()), len(alpha))

    meta = json.loads((root / "poses.json").read_text())
    for body in ("neutral", "stocky"):
        for view in meta["views"]:
            base = root / "renders" / body
            ref = base / "reference/neutral" / view
            source, q = load(ref)
            for path in [ref] + [base / "train" / name / view for name in meta["poses"]["train"]]:
                target, z = load(path)
                p = fit(source, target, q)
                for side in (0, 1):
                    yield features(source, target, q, p, side), (z - p)[10 + side : 14 : 2].ravel()


@lru_cache(maxsize=1)
def calibrate(root=ROOT):
    x, y = map(np.stack, zip(*examples(root)))
    return x, np.linalg.solve(_kernel(x, x) + np.eye(len(x)) * 0.05, y)


def correct(source, target, q, p, model):
    """Adjust both knee and ankle coordinates. Leave the projected toe estimates intact."""
    if source.shape != (96, 96) or target.shape != source.shape:
        raise ValueError("Boot calibration expects 96 x 96 body tiles")
    x, coef = model
    f = np.stack([features(source, target, q, p, i) for i in (0, 1)])
    delta = _kernel(f, x) @ coef
    result = p.copy()
    result[10:14] += delta.reshape(2, 2, 2).transpose(1, 0, 2).reshape(4, 2)
    return result


def canonical_correct(source, target, q, p, model):
    """Map a rightward neutral foot to the learned leftward camera convention."""
    if np.mean(q[14:16, 0] - q[12:14, 0]) <= 1:
        return correct(source, target, q, p, model)

    def mirror(points):
        result = points.copy()
        result[:, 0] = source.shape[1] - result[:, 0]
        return result

    return mirror(correct(source[:, ::-1], target[:, ::-1], mirror(q), mirror(p), model))


def split_warp(art, q, p):
    """Assign reference pixels once. Project each leg without borrowing its neighbor's motion."""
    n = len(art)
    if art.shape[:2] != (n, n) or art.ndim not in (2, 3):
        raise ValueError("Expected square alpha or premultiplied RGBA")
    yy, xx = np.mgrid[:n, :n]
    xy = np.stack((xx.ravel(), yy.ravel()), axis=1) + 0.5
    left = (skin(xy, q, n, "boots")[:, 10:16:2].sum(1) > 0.5).reshape(n, n)
    out = []
    for i, mask in ((12, left), (13, ~left)):
        delta = q[i] - p[i]
        offset = xy - p[i]

        def fraction(vector):
            return np.clip((offset @ vector) / max(1, vector @ vector), 0, 1)[:, None]

        shin = fraction(p[i - 2] - p[i])
        foot = fraction(p[i + 2] - p[i])
        coords = xy + delta + shin * (q[i - 2] - p[i - 2] - delta)
        coords += foot * (1 - shin) * (q[i + 2] - p[i + 2] - delta)
        grid = (coords - 0.5)[:, ::-1].T.reshape(2, n, n)

        def sample(channel):
            return map_coordinates(channel * mask, grid, order=1, mode="grid-constant")

        out.append(
            sample(art) if art.ndim == 2 else np.stack([sample(c) for c in art.transpose(2, 0, 1)], axis=-1)
        )
    if art.ndim == 2:
        return np.maximum(*out)
    # Copy the more opaque sample as a whole to avoid synthesizing a third color.
    return np.where(out[0][..., 3:] >= out[1][..., 3:], *out)
