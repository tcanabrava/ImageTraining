"""Fit two articulated neutral legs to a sequence of bare silhouettes."""

from ctypes import CDLL, c_int, c_void_p
from itertools import product

import numpy as np
from scipy.optimize import least_squares


def camera(yaw, pitch):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0], [s * np.sin(pitch), -c * np.sin(pitch), -np.cos(pitch)]])


def register(rest, q):
    # Fit the view using only pairs of marked reference joints.
    def residual(x):
        scale, yaw, pitch = x
        pred = rest @ camera(yaw, pitch).T * scale
        bias = (q - pred).mean((0, 1))
        return (q - pred - bias).ravel()

    result = least_squares(residual, [48, 0, 0.1], bounds=([25, -1.57, -0.5], [80, 1.57, 0.5]))
    scale, yaw, pitch = result.x
    return scale * camera(yaw, pitch)


def rasterizer(path):
    paint = CDLL(str(path)).paint
    paint.argtypes = [c_void_p, c_void_p, *([c_int] * 5), c_void_p]
    paint.restype = None

    def draw(xy, faces, factor=2):
        xy = np.ascontiguousarray(xy, np.float32)
        faces = np.ascontiguousarray(faces, np.int32)
        if (
            xy.ndim != 3
            or xy.shape[2] != 2
            or not np.isfinite(xy).all()
            or faces.ndim != 2
            or faces.shape[1] != 3
            or not len(faces)
            or faces.min() < 0
            or faces.max() >= xy.shape[1]
        ):
            raise ValueError("Invalid projected mesh")
        if factor not in (1, 2, 3, 4):
            raise ValueError("Invalid sampling factor")
        n = 96 * factor
        masks = np.zeros((len(xy), n, n), dtype=np.uint8)
        paint(
            xy.ctypes.data, faces.ctypes.data, len(faces), xy.shape[1], len(xy), n, factor, masks.ctypes.data
        )
        return masks.reshape(len(xy), 96, factor, 96, factor).mean((2, 4), dtype=np.float32)

    return draw


class Leg:
    def __init__(self, template, draw, q, side):
        self.draw = draw
        self.faces = template["faces"]
        self.rest = template["joints"][side]
        self.proj = register(template["joints"], q[8:16].reshape(4, 2, 2).transpose(1, 0, 2))
        self.q = q[8 + side : 16 : 2]
        self.xyz = template["xyz"] * np.array([1 - 2 * side, 1, 1])
        self.weights = template["weights"]
        self.basis = self.prepare(self.xyz)

    def prepare(self, xyz):
        # Linear blend skinning, factored into three rotations around world X.
        w = self.weights
        local = (xyz[:, None] - self.rest[:3]) * w[..., None]
        local[:, 0] += (w[:, 1:].sum(1))[:, None] * (self.rest[1] - self.rest[0])
        local[:, 1] += w[:, 2:] * (self.rest[2] - self.rest[1])
        return local.reshape(len(w), 9)

    def project(self, angles):
        theta = np.deg2rad(angles).cumsum(axis=1)
        p = self.proj.T
        c, s = np.cos(theta)[..., None], np.sin(theta)[..., None]
        rot = np.stack((p[0] + s * 0, c * p[1] + s * p[2], c * p[2] - s * p[1]), axis=2)
        d = np.einsum("kd,nkdj->nkj", np.diff(self.rest, axis=0), rot - p)
        joints = self.q + np.pad(d.cumsum(1), ((0, 0), (1, 0), (0, 0)))
        bias = self.weights @ (self.q[:3] - self.rest[:3] @ p)
        xy = self.basis @ rot.reshape(-1, 9, 2) + self.rest[0] @ p + bias
        return xy, joints

    def masks(self, angles, factor=2):
        xy, joints = self.project(angles)
        return self.draw(xy, self.faces, factor), joints


def candidates(legs, targets, n=48, keep=16):
    angles = np.array(list(product(range(-36, 37, 4), range(-56, 1, 5), [-12, 0, 12])), float)
    angles = np.vstack((angles, [0, 0, 0]))
    start = int(legs[0].q[0, 1] + 8)
    initial = legs[0].q[2, 0] - legs[1].q[2, 0]
    sl = np.s_[:, start:, :]
    obs = targets[sl].reshape(len(targets), -1).astype(np.float32)
    banks = []
    for leg in legs:
        samples = [leg.masks(a) for a in np.array_split(angles, 8)]
        raw = np.concatenate([mask[sl] for mask, _ in samples])
        ankle = np.concatenate([j[:, 2, 0] for _, j in samples])
        masks = raw.reshape(len(raw), -1)
        # Penalize spill while rewarding long visible limbs.
        score = (masks**2).sum(1) - 1.25 * (obs @ masks.T)
        # Keep a rest pose to ensure the fixed-order control always has a path.
        idx = np.argsort(score[:, :-1], axis=1)[:, :n]
        idx = np.column_stack((idx, np.full(len(obs), len(angles) - 1)))
        banks.append((angles[idx], masks[idx], ankle[idx]))
    result = []
    for i, y in enumerate(obs):
        a, b = [bank[0][i] for bank in banks]
        left, right = [bank[1][i] for bank in banks]
        union = np.maximum(left[:, None], right[None])
        error = ((union - y) ** 2).sum(2)
        crossed = (banks[0][2][i, :, None] - banks[1][2][i, None, :]) * initial < 0
        order = np.argsort(error.ravel())
        flags = crossed.ravel()[order]
        # Include the strongest alternatives in each order, even during overlap.
        subset = np.r_[order[~flags][: keep // 2], order[flags][: keep // 2]]
        if len(subset) < keep:
            extra = order[~np.isin(order, subset)]
            subset = np.r_[subset, extra[: keep - len(subset)]]
        l, r = np.unravel_index(subset, error.shape)
        result.append((np.stack((a[l], b[r]), axis=1), error[l, r], crossed[l, r]))
    return tuple(np.stack(items) for items in zip(*result))


def path_indices(angles, costs, weight):
    """Minimize accumulated silhouette mismatch and squared joint acceleration."""
    if len(angles) < 3 or not weight:
        return costs.argmin(1)
    features = angles.cumsum(-1).reshape(*angles.shape[:2], -1)
    pair = costs[0, :, None] + costs[1, None, :]
    previous = []
    for i in range(2, len(angles)):
        d = features[i - 2, :, None, None] + features[i, None, None, :] - 2 * features[i - 1, None, :, None]
        value = pair[:, :, None] + weight * (d * d).sum(-1)
        previous.append(value.argmin(0))
        pair = value.min(0) + costs[i]
    path = list(np.unravel_index(pair.argmin(), pair.shape))[::-1]
    for pointers in reversed(previous):
        path.append(pointers[path[-1], path[-2]])
    return np.array(path[::-1])


def projected_joints(legs, angles):
    joints = np.stack([leg.project(angles[:, i])[1] for i, leg in enumerate(legs)], axis=2)
    return joints.reshape(len(angles), 8, 2)


def track(template, draw, q, targets):
    """Return joint sequences for fixed order, free order and temporal tracking."""
    if (
        targets.ndim != 3
        or not len(targets)
        or targets.shape[1:] != (96, 96)
        or not np.isfinite(targets).all()
        or not (targets.max(axis=(1, 2)) > 0).all()
    ):
        raise ValueError("Expected nonempty 96 x 96 body silhouettes")
    legs = [Leg(template, draw, q, i) for i in range(2)]
    a, s, crossing = candidates(legs, targets)
    paths = dict(
        ordered=np.where(crossing, np.inf, s).argmin(1), single=s.argmin(1), tracked=path_indices(a, s, 0.001)
    )
    result = {}
    for name, ix in paths.items():
        joint = np.tile(q, (len(targets), 1, 1))
        joint[:, 8:16] = projected_joints(legs, a[np.arange(len(ix)), ix])
        result[name] = joint
    return result
