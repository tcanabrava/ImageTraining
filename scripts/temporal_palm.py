"""Offline fusion for one ordered clip. No target masks or rig parameters enter this module."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

from measure_palm_anatomy import digest
from palm_projection import FRACTION
from predict_palm import predict
from refine_palm import load_local, refine, two_mark_pose
import train_joint_grip as joint

OUTPUT = Path("runs/blender-palm-temporal")
CONFIG = Path("configs/blender-palm-temporal.json")
OFFSETS = (-0.16, 0.0, 0.16)


def flat(image):
    result = Image.new("RGBA", image.size, (153, 153, 153, 255))
    result.putalpha(image.getchannel("A"))
    return result


def aligned(axes, unit):
    """Match the dedicated 2D direction while preserving foreshortening and roll."""

    def angle(v):
        return np.arctan2(v[..., 1], v[..., 0])

    turn = angle(unit) - angle(axes[..., 0, :2])
    c, s = np.cos(turn), np.sin(turn)
    zero = np.zeros_like(c)
    rz = np.stack([c, s, zero, -s, c, zero, zero, zero, zero + 1], -1).reshape(*turn.shape, 3, 3)
    return axes @ rz


def proper(values):
    u, _, v = np.linalg.svd(values)
    u[..., :, -1] *= np.sign(np.linalg.det(u @ v))[..., None]
    return u @ v


def distance(a, b):
    # Frobenius distance between two rotations, normalized to radians near zero.
    return np.linalg.norm(a - b, axis=(-2, -1)) / np.sqrt(2.0)


def track(points, rotations, size):
    """Second-order dynamic programming over two estimates and their midpoint."""
    midpoint = points.mean(0)
    mean_rot = proper(rotations.mean(0))
    n = len(midpoint)
    if n < 3:
        return midpoint, mean_rot
    # Prefer the midpoint where both methods describe the same pose.
    agree = (np.linalg.norm(points[0] - points[1], axis=1) < size * FRACTION / 4) & (
        distance(*rotations) < 0.32
    )
    grips = np.stack([midpoint, *points], 1)
    bases = np.stack([mean_rot, *rotations], 1)
    penalty = np.zeros((n, 3))
    penalty[:, 1:] = 0.25
    penalty[agree, 1:] = np.inf
    cost = penalty[0, :, None] + penalty[1, None, :]
    previous = []
    for i in range(2, n):

        def second(x):
            return x[i - 2, :, None, None] + x[i, None, None, :] - 2 * x[i - 1, None, :, None]

        delta = second(grips) / (size * 0.015)
        turn = second(bases) / (0.20 * np.sqrt(2))
        accel = np.linalg.norm(delta, axis=-1) + np.linalg.norm(turn, axis=(-1, -2))
        total = cost[:, :, None] + accel + penalty[i, None, None, :]
        previous.append(total.argmin(0))
        cost = total.min(0)
    path = np.empty(n, dtype=int)
    path[-2:] = np.unravel_index(cost.argmin(), cost.shape)
    for i in reversed(range(n - 2)):
        path[i] = previous[i][path[i + 1], path[i + 2]]
    return grips[np.arange(n), path], bases[np.arange(n), path]


def smooth(rotations, strength, adaptive):
    """Dampen changes of angular velocity. Solve for corrections in the local rotation frame."""
    n = len(rotations)
    if n < 3:
        return rotations.copy()
    steps = rotations[1:] @ rotations[:-1].transpose(0, 2, 1)
    velocities = Rotation.from_matrix(steps).as_rotvec()
    change = np.diff(velocities, axis=0)
    # The second difference of the small rotation offsets approximates their
    # effect on angular acceleration. Each triple contributes to a banded system.
    weights = np.full(n - 2, strength, dtype=float)
    if adaptive:
        weights /= 1 + (np.linalg.norm(change, axis=1) / 0.24) ** 4
    from scipy.linalg import solveh_banded

    band = np.zeros((3, n))
    band[0] = 1.0
    rhs = np.zeros((n, 3))
    for j, k in enumerate([1.0, -2.0, 1.0]):
        band[0, j : j + n - 2] += k * k * weights
        rhs[j : j + n - 2] -= k * weights[:, None] * change
    band[1, :-2] -= 2 * weights
    band[1, 1:-1] -= 2 * weights
    band[2, :-2] = weights
    correction = solveh_banded(band, rhs, lower=True)
    return Rotation.from_rotvec(correction).as_matrix() @ rotations


def transforms(grips, bases, neutral, axis):
    poses = []
    for grip, basis in zip(grips, bases, strict=True):
        unit = basis[0, :2].copy()
        norm = np.linalg.norm(unit)
        if norm < 1e-8:
            raise ValueError("Degenerate direction")
        poses.append(two_mark_pose(None, grip, unit / norm, basis, neutral, axis, True))
    return poses


def options(grips, bases, neutrals, axis, size):
    source = proper(neutrals.mean(0))
    middle = grips.mean(0), proper(bases.mean(0))
    path = track(grips, bases, size)

    def project(p):
        return transforms(*p, source, axis)

    return dict(
        independent=project(middle),
        track=project(path),
        uniform=project((path[0], smooth(path[1], 0.6, False))),
        adaptive=project((path[0], smooth(path[1], 0.6, True))),
        strong=project((path[0], smooth(path[1], 3.0, True))),
    )


@torch.inference_mode()
def observe(reference, paths, grip, endpoint, seed, mode, hashes, *, controls=False):
    """Only paths and neutral marks. The caller separates clips before temporal fusion."""
    initial = predict(reference, paths, grip, endpoint, "spatial_expanded", seed)
    hashes.update(initial["checkpoints"])
    hashes[str(joint.PARENT / f"seed-{seed}" / "attachment.pt")] = initial["encoder_sha256"]
    axis = np.subtract(endpoint, grip)
    images = [joint.image(p) for p in paths]
    neutral = joint.image(reference)
    poses = [[*r["grip"], *np.subtract(r["endpoint"], r["grip"])] for r in initial["frames"]]
    result = {}
    if controls:
        model = load_local("large", seed, hashes)
        _, _, ref = refine(model, [neutral], [[*grip, *axis]])
        points, units, bases = refine(model, images, poses)
        result["legacy"] = [
            two_mark_pose(p, g, u, b, ref[0], axis, True)
            for p, g, u, b in zip(poses, points, units, bases, strict=True)
        ]
        if mode == "silhouette":
            _, _, ref = refine(model, [neutral], [[*grip, *axis]], offsets=OFFSETS)
            points, units, bases = refine(model, images, poses, offsets=OFFSETS)
            result["standard"] = transforms(
                points, aligned(bases.astype(float), units.astype(float)), ref[0], axis
            )
    model = load_local(mode, seed, hashes)
    if mode == "silhouette":
        images = [flat(im) for im in images]
        neutral = flat(neutral)
    _, _, ref = refine(model, [neutral], [[*grip, *axis]], offsets=OFFSETS)
    points, units, bases = refine(model, images, poses, offsets=OFFSETS)
    result.update(
        grips=points.astype(float),
        bases=aligned(bases.astype(float), units.astype(float)),
        neutral=ref[0].astype(float),
    )
    if controls:
        result["individual"] = transforms(result["grips"], result["bases"], result["neutral"], axis)
        result.setdefault("standard", result["individual"])
    return result


def key_directions(poses, angles):
    """Interpolate the shorter signed turn, retaining every other fitted parameter."""
    if len(poses) < 2 or len(angles) != 2 or not np.isfinite(angles).all():
        raise ValueError("Provide two finite screen angles for at least two frames")
    start, end = angles
    difference = (end - start + 180) % 360 - 180
    if difference == -180 and end > start:
        difference = 180
    radians = np.deg2rad(np.linspace(start, start + difference, len(poses)))
    length = np.linalg.norm(np.asarray(poses)[:, 2:4], axis=1)
    return [
        [*p[:2], float(l * np.cos(t)), float(l * np.sin(t)), *p[4:]]
        for p, l, t in zip(poses, length, radians, strict=True)
    ]


def fixed_position(poses, point):
    if np.shape(point) != (2,) or not np.isfinite(point).all():
        raise ValueError("Provide a finite grip in canvas pixels")
    return [[*point, *p[2:]] for p in poses]
