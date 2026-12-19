"""Estimate yaw and articulate a generic body from a single neutral reference."""

from itertools import product

import numpy as np
from scipy.ndimage import shift
from scipy.signal import correlate
from scipy.spatial.transform import Rotation

from leg_track import register, path_indices
from moving_legs import SideLeg, translation, refine


def rotations(template, q, yaw):
    p = register(template["joints"], q[8:16].reshape(4, 2, 2).transpose(1, 0, 2))
    rot = Rotation.from_euler("z", np.asarray(yaw)[:, None], degrees=True).as_matrix()
    return p @ rot


def facing(template, body, draw, q, targets):
    """Align the top of the body independently of the fitted legs."""
    yaw = np.arange(-48, 49, 4)
    proj = rotations(template, q, yaw)
    center = q[8:10].mean(0)
    xyz = body["xyz"] - template["joints"][:, 0].mean(0)
    images = draw(xyz @ proj.swapaxes(-1, -2) + center, body["faces"], 2)
    w = (np.indices((96, 96))[0] < int(center[1])).astype(float)
    # For each yaw, minimize the upper-body squared error over translations.
    # Full correlation reverses the template index and centers lag zero at 95.
    costs = []
    for t in targets:
        a = correlate(t**2, w, mode="same")[39:58, 33:64]
        b = correlate(t[None], images * w, mode="full")[:, 86:105, 80:111][::-1]
        scores = a[None] - 2 * b + (images**2 * w).sum((1, 2))[:, None, None]
        costs.append(scores.min((1, 2)))
    features = np.tile(yaw[None, :, None], (len(targets), 1, 1))
    indices = path_indices(features, np.stack(costs) + 0.012 * yaw**2, 0.1)
    if np.max(abs(yaw[indices])) <= 8:
        indices[:] = len(yaw) // 2
    return yaw[indices], images[indices], proj[indices]


def oriented_legs(template, draw, q, proj):
    origin = template["joints"][:, 0].mean(0)
    legs = [SideLeg(template, draw, q, i) for i in range(2)]
    for leg in legs:
        leg.q = leg.q + (leg.rest - origin) @ (proj - leg.proj).T
        leg.proj = proj
    return legs


def coarse_angles():
    return np.array(list(product(range(-32, 33, 8), range(-54, 1, 9), [0], range(-16, 17, 8))), float)


def proposals(legs, target, start):
    """Search both legs and keep alternatives for the temporal pass."""
    angles = coarse_angles()
    y = target[start:].astype(np.float32)
    masks = []
    choices = []
    for leg in legs:
        a = leg.masks(angles)[0][:, start:]
        coverage = 2 if abs(leg.proj[0, 1]) < 20 else 1.25
        cost = (a * (a - coverage * y)).sum((1, 2))
        keep = cost.argsort()[:32]
        masks.append(a[keep])
        choices.append(angles[keep])
    error = ((np.maximum(masks[0][:, None], masks[1][None]) - y) ** 2).sum((2, 3))
    l, r = np.unravel_index(error.ravel().argsort()[:16], error.shape)
    return np.stack((choices[0][l], choices[1][r]), axis=1), error[l, r]


def solve(template, body, draw, q, source, targets):
    yaw, images, proj = facing(template, body, draw, q, targets)
    if not yaw.any():
        return yaw, []
    start = int(q[8, 1] + 8)
    frames = []
    options = []
    for angle, base, p, target in zip(yaw, images, proj, targets):
        delta = translation(base if angle else source, target, q)
        aligned = shift(target, -delta[::-1], order=1, mode="grid-constant")
        legs = oriented_legs(template, draw, q, p)
        options.append(proposals(legs, aligned, start))
        frames.append((legs, delta, aligned))
    a, s = [np.stack(v) for v in zip(*options)]
    features = a.copy()
    features[..., 3] -= a[..., :3].sum(-1)
    indices = path_indices(features, s, 0.001)
    result = []
    for i, ((legs, delta, y), ix) in enumerate(zip(frames, indices)):
        chosen = a[i, ix][None]
        for _ in range(2):
            chosen = refine(legs, chosen, y[None], start)
        points = q.copy()
        for j, leg in enumerate(legs):
            points[8 + j : 16 : 2] = leg.project(chosen[:, j])[1][0] + delta
        result.append((legs, delta, chosen[0], points))
    return yaw, result
