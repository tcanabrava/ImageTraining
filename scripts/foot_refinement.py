"""Refine several plausible leg poses in the target image before selecting a trajectory."""

from copy import copy
from itertools import product

import numpy as np

from leg_track import path_indices, projected_joints
from turn_pose import coarse_angles


def grid(steps):
    return np.array(list(product(*[[-r, 0, r] if r else [0.0] for r in steps])), float)


def masks(leg, delta, angles, start, factor):
    # Project onto the original pixel grid. Resampling the observation first blurs the toes.
    out = []
    for chunk in np.array_split(angles, (len(angles) + 127) // 128):
        xy = leg.project(chunk)[0]
        out.append(leg.draw(xy + delta, leg.faces, factor)[:, start:].copy())
    return np.concatenate(out)


def rank_pairs(legs, delta, y, start, choices, factor):
    banks = []
    angles = []
    for leg, options in zip(legs, choices, strict=True):
        m = masks(leg, delta, options, start, factor)
        coverage = 2 if abs(leg.proj[0, 1]) < 20 else 1.25
        costs = (m * (m - coverage * y)).sum((1, 2))
        # Always include the previous fit so both legs can stay where they were.
        keep = np.r_[0, 1 + costs[1:].argsort()[:31]]
        banks.append(m[keep])
        angles.append(options[keep])
    errors = ((np.maximum(banks[0][:, None], banks[1][None]) - y) ** 2).sum((2, 3))
    i, j = np.unravel_index(np.argsort(errors, axis=None), errors.shape)
    return np.stack((angles[0][i], angles[1][j]), axis=1), errors[i, j]


def expand(center, seeds, steps, count):
    """Expand distinct limb poses. Several of the best pairs can share the same foot."""
    result = []
    for side in range(2):
        _, ix = np.unique(seeds[:, side], axis=0, return_index=True)
        ix = np.sort(ix)[:count]
        v = seeds[ix, side, None, :] + steps[None]
        u = np.vstack((center[side], v.reshape(-1, 4)))
        _, indices = np.unique(u, axis=0, return_index=True)
        result.append(u[np.sort(indices)])
    return result


def candidates(frame, target, window=None):
    """Keep 24 refined pairs. A supplied window seeds the benchmark's second search."""
    legs, delta, base, p = frame
    start = int(p[8, 1] + 8)
    y = target[start:].astype(np.float32)
    if window is None:
        coarse = coarse_angles()
        choices = [np.vstack((a, coarse)) for a in base]
        a, _ = rank_pairs(legs, delta, y, start, choices, 2)
        first = 6
    else:
        a = np.concatenate((window.mean(0, keepdims=True), window, base[None]))
        first = 4
    for count, step, factor in [(first, [3, 4, 9, 3], 2), (3, [1.5, 2, 4, 1], 3)]:
        options = expand(base, a, grid(step), count)
        a, s = rank_pairs(legs, delta, y, start, options, factor)
    return a[:24], s[:24]


def sole_offsets(frame, options):
    """Approximate relative sole heights in pixels, assuming negligible translation in depth."""
    legs, delta, _, _ = frame
    z = []
    for i, leg in enumerate(legs):
        vertical = copy(leg)
        scale = np.linalg.norm(leg.proj[0])
        vertical.proj = np.array([[0, 0, scale], [0, 0, 0.0]])
        vertical.q = leg.rest @ vertical.proj.T
        xyz, _ = vertical.project(options[:, i])
        z.append(xyz[:, :, 0].min(axis=1) - delta[1])
    return np.stack(z, axis=1)


def select(angles, costs, weight=0.0005):
    features = angles.copy()
    # path_indices integrates relative rotations. Sideways bend is already absolute.
    features[..., 3] -= angles[..., :3].sum(-1)
    ix = path_indices(features, costs, weight)
    return angles[np.arange(len(angles)), ix]


def apply_angles(frames, path):
    result = []
    for (legs, delta, _, original), angles in zip(frames, path, strict=True):
        points = original.copy()
        points[8:16] = projected_joints(legs, angles[None])[0] + delta
        result.append((legs, delta, angles, points))
    return result


def refine_clip(frames, targets):
    angles, costs = [
        np.stack(group) for group in zip(*(candidates(f, t) for f, t in zip(frames, targets, strict=True)))
    ]
    return apply_angles(frames, select(angles, costs))
