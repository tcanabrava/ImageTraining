"""Estimate pelvis translation, then fit forward and sideways leg motion."""

from itertools import product

import numpy as np
from scipy.ndimage import map_coordinates, shift
from scipy.optimize import least_squares
from scipy.signal import correlate
from scipy.spatial.transform import Rotation

from leg_track import Leg, path_indices, projected_joints, track


def translation(source, target, q):
    """Align the waist patch, using crown height as a vertical prior."""
    x0, y0 = q[8:10].mean(0)
    y, x = np.mgrid[:96, :96]
    area = (abs(x + 0.5 - x0) < 12) & (y + 0.5 < y0 + 5) & (y + 0.5 > y0 - 13)

    def top(im):
        row = im.max(1)
        peak = np.argmax(row >= 0.5)
        return peak - (row[peak - 1] if peak else 0) + 1 - row[peak]

    dy = top(target) - top(source)
    scores = correlate(target**2, area.astype(float), mode="same") - 2 * correlate(
        target, area * source, mode="same"
    )
    scores += 1.5 * (y - 48 - dy) ** 2
    j, i = np.unravel_index(scores[41:56, 32:65].argmin(), (15, 33))

    def residual(d):
        patch = map_coordinates(target, [y[area] + d[1], x[area] + d[0]], order=1, mode="grid-constant")
        return np.r_[patch - source[area], (d[1] - dy) * 1.5]

    return least_squares(
        residual, [i - 16 + 0.01, j - 7 + 0.01], loss="soft_l1", f_scale=0.2, bounds=([-17, -8], [17, 8])
    ).x


class SideLeg(Leg):
    def project(self, angles):
        # The thigh rotates about X and Y. Lower leg and foot bend around local X.
        thigh = Rotation.from_euler("XY", angles[:, [0, 3]], degrees=True)
        theta = np.column_stack((np.zeros(len(angles)), angles[:, 1:3].cumsum(1)))
        local = Rotation.from_euler("x", theta.reshape(-1, 1), degrees=True).as_matrix().reshape(-1, 3, 3, 3)
        p = self.proj.T
        rot = (thigh.as_matrix()[:, None] @ local).swapaxes(-2, -1) @ p
        d = np.einsum("kd,nkdj->nkj", np.diff(self.rest, axis=0), rot - p)
        joints = self.q + np.pad(d.cumsum(1), ((0, 0), (1, 0), (0, 0)))
        bias = self.weights @ (self.q[:3] - self.rest[:3] @ p)
        xy = self.basis @ rot.reshape(-1, 9, 2) + self.rest[0] @ p + bias
        return xy, joints


def shortlist(leg, observations, start, sideways):
    bends = np.array(list(product(range(-36, 37, 4), range(-56, 1, 5), [-12, 0, 12], [0])), float)
    lateral = np.array(
        list(product(range(-36, 37, 6), range(-55, 1, 6), [-12, 0, 12], [-16, -12, -8, -4, 4, 8, 12, 16])),
        float,
    )
    angles = np.vstack((bends, lateral if sideways else lateral[:0], [0, 0, 0, 0]))
    # Front-view silhouettes separate the legs. Reward covering the whole limb.
    coverage = 2 if abs(leg.proj[0, 1]) < 20 else 1.25
    blocks = []
    for i in range(0, len(angles), 96):
        masks, joints = leg.masks(angles[i : i + 96])
        pixels = masks[:, start:].reshape(len(masks), -1)
        score = (pixels**2).sum(1) - coverage * (observations @ pixels.T)
        blocks.append((score, pixels.copy(), joints[:, 2, 0]))
    scores = np.concatenate([b[0] for b in blocks], axis=1)
    keep = np.argsort(scores[:, :-1], axis=1)[:, :48]
    keep = np.column_stack((keep, np.full(len(keep), len(angles) - 1)))
    return (
        angles[keep],
        np.concatenate([b[1] for b in blocks])[keep],
        np.concatenate([b[2] for b in blocks])[keep],
    )


def lateral_paths(legs, q, targets, sideways=True):
    start = int(q[8, 1] + 8)
    obs = targets[:, start:].reshape(len(targets), -1).astype(np.float32)
    left, right = [shortlist(leg, obs, start, sideways) for leg in legs]
    angles = []
    costs = []
    for i, y in enumerate(obs):
        union = np.maximum(left[1][i, :, None], right[1][i, None])
        error = ((union - y) ** 2).sum(2)
        crossed = (left[2][i, :, None] - right[2][i, None]) * (q[12, 0] - q[13, 0]) < 0
        order = np.argsort(error.ravel())
        flags = crossed.ravel()[order]
        subset = np.r_[order[~flags][:8], order[flags][:8]]
        if len(subset) < 16:
            subset = np.r_[subset, order[~np.isin(order, subset)][: 16 - len(subset)]]
        l, r = np.unravel_index(subset, error.shape)
        angles.append(np.stack((left[0][i, l], right[0][i, r]), axis=1))
        costs.append(error[l, r])
    a, s = np.stack(angles), np.stack(costs)
    # path_indices integrates relative bends. The lateral coordinate is absolute.
    features = a.copy()
    features[..., 3] -= a[..., :3].sum(-1)
    result = {}
    for name, weight in (("lateral_single", 0), ("lateral", 0.001)):
        indices = path_indices(features, s, weight)
        chosen = a[np.arange(len(indices)), indices]
        points = np.tile(q, (len(targets), 1, 1))
        points[:, 8:16] = projected_joints(legs, chosen)
        result[name] = points
        if name == "lateral" and sideways:
            refined = refine(legs, chosen, targets, start)
            points = points.copy()
            points[:, 8:16] = projected_joints(legs, refined)
            result["refined"] = points
    return result


def estimate(template, draw, q, source, targets, *, controls=False):
    """Fit bare, ordered silhouettes using an aligned neutral body and its landmarks."""
    if (
        source.shape != (96, 96)
        or targets.ndim != 3
        or not len(targets)
        or targets.shape[1:] != source.shape
        or not np.isfinite(source).all()
        or not np.isfinite(targets).all()
        or source.max() < 0.5
        or (targets.max(axis=(1, 2)) < 0.5).any()
    ):
        raise ValueError("Expected nonempty 96 x 96 body silhouettes")
    if (
        q.shape != (18, 2)
        or not np.isfinite(q).all()
        or not (q[8:10, 1] > 13).all()
        or not (q[8:10, 1] < 87).all()
    ):
        raise ValueError("Invalid neutral hip landmarks")
    delta = np.stack([translation(source, t, q) for t in targets])
    aligned = np.stack([shift(t, -d[::-1], order=1, mode="grid-constant") for t, d in zip(targets, delta)])
    legs = [SideLeg(template, draw, q, i) for i in range(2)]
    result = lateral_paths(legs, q, aligned)
    if controls:
        result["translated"] = track(template, draw, q, aligned)["tracked"]
        result["rescore"] = lateral_paths(legs, q, aligned, sideways=False)["lateral"]
    for points in result.values():
        points[:, 8:16] += delta[:, None]
    return result


def refine(legs, chosen, targets, start):
    """Refine the best temporal pair by fitting smaller angular increments."""
    steps = np.array(list(product([-3, 0, 3], [-3, 0, 3], [-6, 0, 6], [-2, 0, 2])))
    out = []
    for angles, y in zip(chosen, targets):
        options = angles[:, None, :] + steps[None]
        masks = [leg.masks(a)[0][:, start:] for leg, a in zip(legs, options)]
        # First find changes that help in the presence of the other leg.
        center = len(steps) // 2
        order = []
        for i in range(2):
            pair = np.maximum(masks[i], masks[1 - i][center])
            costs = ((pair - y[start:]) ** 2).sum((1, 2))
            order.append(np.r_[center, np.argsort(costs)[:16]])
        left, right = order
        pair = np.maximum(masks[0][left, None], masks[1][right][None])
        error = ((pair - y[start:]) ** 2).sum((2, 3))
        i, j = np.unravel_index(error.argmin(), error.shape)
        out.append(np.stack((options[0, left[i]], options[1, right[j]])))
    return np.array(out)
