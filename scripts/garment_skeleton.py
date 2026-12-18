"""Fit a projected skeleton to body outlines and transfer a neutral garment."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from skeleton_fit import outline
from equipment_fitter.pose import LANDMARKS

# A virtual crown and pelvis complete the 16 landmark rig.
BONES = np.array(
    [
        (0, 16),
        (0, 1),
        (1, 2),
        (1, 3),
        (2, 4),
        (3, 5),
        (4, 6),
        (5, 7),
        (1, 17),
        (8, 9),
        (8, 10),
        (9, 11),
        (10, 12),
        (11, 13),
        (12, 14),
        (13, 15),
    ]
)
PARTS = {"hat": [0], "jacket": [2, 3, 4, 5, 6, 7, 8], "pants": [9, 10, 11, 12, 13], "boots": [12, 13, 14, 15]}


def rig(source_joints, size):
    q = np.array([source_joints[k] for k in LANDMARKS], dtype=float) * size
    if q.shape != (16, 2) or not np.isfinite(q).all():
        raise ValueError("Expected 16 finite normalized joints")
    return np.vstack((q, q[0] + 1.6 * (q[0] - q[1]), (q[8] + q[9]) / 2))


def skin(xy, q, size, category=None):
    """Project points onto nearby bones, interpolating their endpoint motion."""
    bones = BONES if category is None else BONES[PARTS[category]]
    start, end = q[bones].transpose(1, 0, 2)
    d = end - start
    delta = xy[:, None, :] - start
    t = np.clip((delta * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-8), 0, 1)
    dist2 = ((delta - t[..., None] * d) ** 2).sum(-1)
    weight = np.exp(-(dist2 - dist2.min(1, keepdims=True)) / (2 * (size * 0.024) ** 2))
    weight /= weight.sum(1, keepdims=True)
    identity = np.eye(len(q))
    return (weight * (1 - t)) @ identity[bones[:, 0]] + (weight * t) @ identity[bones[:, 1]]


def fit(source, target, q):
    """Estimate joint motion from alpha alone. Joints are in image coordinates."""
    size = len(source)
    if source.shape != target.shape or source.shape != (size, size):
        raise ValueError("Expected equally sized square alpha masks")
    x, y = outline(source), outline(target)
    if min(len(x), len(y)) < 4:
        raise ValueError("Empty body outline")
    if np.array_equal(source, target):
        return q.copy()
    w = skin(x, q, size)
    # Symmetric contour matching lets both missing and protruding limbs pull the fit.
    tree = cKDTree(y)
    edges = np.eye(len(q))[BONES[:, 1]] - np.eye(len(q))[BONES[:, 0]]
    prior = 1.0 * (edges.T @ edges) + np.eye(len(q)) * 0.22
    shift = np.zeros_like(q)
    for step in range(32):
        points = x + w @ shift
        dist, j = tree.query(points)
        reverse, i = cKDTree(points).query(y)
        weights = np.vstack([w, w[i]])
        delta = np.vstack([y[j] - x, y - x[i]])
        width = max(0.021, 0.12 * 0.88**step) * size
        weighted = weights.T / (1 + (np.r_[dist, reverse] / width) ** 2)
        shift = np.linalg.solve(weighted @ weights + prior, weighted @ delta)
    return q + shift


def warp(alpha, source, target, category):
    """Inverse skin the target pixels. Accept scalar alpha or a premultiplied RGBA image."""
    size = len(alpha)
    if alpha.shape[:2] != (size, size) or category not in PARTS:
        raise ValueError("Invalid reference or category")
    yy, xx = np.mgrid[:size, :size]
    xy = np.stack((xx.ravel(), yy.ravel()), axis=1) + 0.5
    coords = (xy + skin(xy, target, size, category) @ (source - target) - 0.5)[:, ::-1].T.reshape(
        2, size, size
    )
    if alpha.ndim == 2:
        return map_coordinates(alpha, coords, order=1, mode="grid-constant")
    return np.stack(
        [map_coordinates(c, coords, order=1, mode="grid-constant") for c in alpha.transpose(2, 0, 1)], axis=-1
    )


def head_shift(source, target):
    """Track the crown as a small rigid patch. Integer shifts preserve pixel art."""
    if source.shape != target.shape or source.ndim not in (2, 3):
        raise ValueError("Expected matched alpha or premultiplied RGBA")
    alpha = source if source.ndim == 2 else source[..., 3]
    other = target if target.ndim == 2 else target[..., 3]
    y, x = np.nonzero(alpha >= 0.5)
    if not len(y) or not np.any(other >= 0.5):
        raise ValueError("Empty head reference or target")
    h = y.max() - y.min() + 1
    top = y.min()
    bottom = min(len(source), top + max(4, int(round(0.22 * h))))
    cols = x[y < bottom]
    left, right = cols.min(), cols.max() + 1
    radius = max(3, round(0.18 * h))
    padding = [(radius, radius)] * 2 + [(0, 0)] * (source.ndim - 2)
    dst = np.pad(target, padding)
    ref = source[top:bottom, left:right]
    patches = np.lib.stride_tricks.sliding_window_view(
        dst[top : bottom + 2 * radius, left : right + 2 * radius], ref.shape[:2], axis=(0, 1)
    )
    if source.ndim == 3:
        ref = ref.transpose(2, 0, 1)
    dy, dx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    # Evaluate one displacement row at a time to bound memory use.
    error = np.array([np.mean(np.abs(row - ref), axis=tuple(range(1, row.ndim))) for row in patches])
    error += 0.001 * (dx**2 + dy**2)
    best = np.unravel_index(error.argmin(), error.shape)
    return np.array([dx[best], dy[best]])
