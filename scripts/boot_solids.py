"""Fit an independent rounded shaft and shoe as an alternative to a skinned boot."""

from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from boot_visibility import bare, visible, fit as fit_shells
from loft_boots import shin_weight


@lru_cache
def box(n=6):
    # Subdivided unit cube rounded to a superellipsoid.
    xyz = []
    faces = []
    for i in range(3):
        for side in (-1, 1):
            start = len(xyz)
            for x in range(n + 1):
                for y in range(n + 1):
                    xyz.append(np.roll([side, 2 * x / n - 1, 2 * y / n - 1], i))
                    if x < n and y < n:
                        a = start + x * (n + 1) + y
                        faces += [[a, a + 1, a + n + 1], [a + 1, a + n + 2, a + n + 1]]
    points = np.array(xyz)
    return points, np.array(faces, np.int32)


def frame(leg, angle, delta):
    """Project the ankle and local axes of the two rigid parts."""
    forward = np.cross(*leg.proj) / np.linalg.norm(leg.proj[0])
    proj = np.vstack([leg.proj, forward])
    thigh = Rotation.from_euler("XY", angle[[0, 3]], degrees=True).as_matrix()
    shin = thigh @ Rotation.from_euler("x", angle[1], degrees=True).as_matrix()
    foot = shin @ Rotation.from_euler("x", angle[2], degrees=True).as_matrix()
    xy = leg.project(angle[None])[1][0, 2] + delta
    ankle = leg.rest[0] + thigh @ (leg.rest[1] - leg.rest[0]) + shin @ (leg.rest[2] - leg.rest[1])
    return np.r_[xy, forward @ ankle], shin.T @ proj.T, foot.T @ proj.T


def bodies(legs, angles, delta):
    return bare(legs, angles, delta), [frame(l, a, delta) for l, a in zip(legs, angles, strict=True)]


def blocks(p):
    # The first nine parameters are lengths in metres. The last is the norm exponent.
    reach, width, rear, low, lift, height, radius, taper, _, roundness = p
    cube, _ = box()
    norm = np.linalg.norm(cube, axis=1, ord=roundness, keepdims=True)
    ball = cube / norm
    toe = ball * [width, (reach + rear) / 2, (0.03 + low) / 2] + [0, (rear - reach) / 2, (0.03 - low) / 2]
    fraction = np.clip(-toe[:, 1] / reach, 0, 1)
    toe[:, 2] += lift * fraction**2
    toe[:, 0] *= 1 - 0.30 * np.maximum(0, lift / 0.08) * fraction**2
    shin = cube / np.linalg.norm(cube, axis=1, ord=3, keepdims=True)
    shin = shin * [radius, radius, (height + 0.05) / 2] + [0, 0, (height - 0.05) / 2]
    shin[:, :2] *= 1 + (taper / radius) * np.maximum(0, shin[:, 2] / height)[:, None] ** 2
    return toe, shin


def cover(rest, pose, p, paint, *, flex_width=None):
    body, frames = pose
    toe, shin = blocks(p)
    _, faces = box()
    chunks = body.copy()
    for i, (ankle, sm, fm) in enumerate(frames):
        offset = np.array([(1 - 2 * i) * p[8], 0, 0])
        axis = rest[i].rest[1] - rest[i].rest[2]
        aligned = shin.copy()
        aligned[:, :2] += shin[:, 2:] * axis[:2] / axis[2]
        for points, transform in ((toe + offset, fm), (aligned + offset, sm)):
            if flex_width is None:
                xyz = points @ transform
            else:
                scale = axis[2] / 0.40
                w = shin_weight(points[:, 1:2] / scale, points[:, 2:3] / scale, flex_width)
                xyz = points @ fm + w * (points @ (sm - fm))
            chunks.append((xyz + ankle, faces, 1))
    return paint(chunks)


def bounds(rest, alpha):
    rows = np.flatnonzero(alpha.max(1) >= 0.5)
    if not len(rows):
        raise ValueError("Empty boot artwork")
    scale = np.linalg.norm(rest[0].proj[0])
    height = np.clip((np.mean([l.q[2, 1] for l in rest]) - rows[0]) / scale, 0.08, 0.36)
    # Reach, half width, heel, sole depth, toe lift, shaft height, radius, flare, lateral offset, exponent.
    start = np.array([0.21, 0.075, 0.07, 0.085, 0.0, height, 0.08, 0.0, 0.0, 4.0])
    lower = np.array([0.14, 0.045, 0.04, 0.055, -0.05, 0.05, 0.05, -0.03, -0.01, 2.0])
    upper = np.array([0.34, 0.12, 0.12, 0.13, 0.16, 0.4, 0.14, 0.08, 0.055, 10.0])
    step = np.array([0.06, 0.02, 0.02, 0.02, 0.055, 0.03, 0.02, 0.03, 0.025, 2.0])
    return start, lower, upper, step


def fit(rest, alpha, paint):
    start, lower, upper, step = bounds(rest, alpha)
    neutral = bodies(rest, np.zeros((2, 4)), 0)

    # The penalty on changes from the initial dimensions also enters the model comparison.
    def loss(q):
        return ((cover(rest, neutral, q, paint) - alpha) ** 2).sum() + 0.15 * (
            ((q - start) / step) ** 2
        ).sum()

    p = start.copy()
    e = loss(p)
    for k in (1.0, 0.5, 0.25):
        for i in (8, 5, 0, 6, 1, 3, 7, 2, 4, 9):
            old = p.copy()
            for sign in (-1, 1):
                q = old.copy()
                q[i] += sign * step[i] * k
                if lower[i] <= q[i] <= upper[i]:
                    val = loss(q)
                    if val < e:
                        p, e = q, val
    return p, e


def coverage(rest, frames, alpha, paint, *, controls=False):
    """Choose one representation per reference with no target-image scores."""
    shells = fit_shells(rest, alpha, paint)["depth_shift"]
    angles = np.zeros((2, 4))
    neutral = visible(rest, angles, 0, shells, paint, bare(rest, angles, 0))
    shell_loss = float(np.square(neutral - alpha).sum())
    params, solid_loss = fit(rest, alpha, paint)
    use_solid = solid_loss < shell_loss
    result = {}
    if controls or use_solid:
        result["solid"] = np.stack([cover(rest, bodies(l, a, d), params, paint) for l, d, a, _ in frames])
    if controls or not use_solid:
        result["shell"] = np.stack([visible(l, a, d, shells, paint, bare(l, a, d)) for l, d, a, _ in frames])
    chosen = "solid" if use_solid else "shell"
    result["selected"] = result[chosen]
    result["decision"] = dict(chosen=chosen, shell_cost=shell_loss, solid_cost=float(solid_loss))
    if controls:
        result["losses"] = np.array([shell_loss, solid_loss])
        result["params"] = params
    return result
