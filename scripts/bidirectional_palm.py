"""Repair jumps across nearly unchanged silhouettes in one uninterrupted clip."""

from pathlib import Path

import numpy as np
from PIL import ImageChops

OUTPUT = Path("runs/blender-palm-bidirectional")
CONFIG = Path("configs/blender-palm-bidirectional.json")


def travel(images):
    """Signed distance along a motion. A step that retraces the silhouette reverses the sign."""
    alpha = [im.getchannel("A") for im in images]

    def distance(i, j):
        return float(np.asarray(ImageChops.difference(alpha[i], alpha[j])).sum()) / 255

    steps = np.array([distance(i, i + 1) for i in range(len(alpha) - 1)])
    sign = 1
    positions = [0.0]
    for i, step in enumerate(steps):
        if i and distance(i - 1, i + 1) < max(step, steps[i - 1]):
            sign *= -1
        positions.append(positions[-1] + sign * step)
    return np.asarray(positions)


def coordinates(poses, size):
    axis = poses[:, 2:4]
    # A common lever keeps the consistency check independent of the artwork length.
    return np.column_stack((poses[:, :2] / size, 0.09 * axis / np.linalg.norm(axis, axis=1, keepdims=True)))


def candidate(poses, positions, i, size, forward):
    j = i + 1
    if not forward and (i == 0 or j == len(poses) - 1):
        return None
    gap = np.linalg.norm(poses[i, :2] - poses[j, :2]) / size
    if not 0.022 <= gap <= 0.10:
        return None
    lo = max(0, i - 3)
    hi = j + 1 if forward else min(j + 4, len(poses))
    nearby = np.r_[lo:i, j + 1 : hi]
    if len(nearby) < 3:
        return None
    scale = np.median(np.abs(np.diff(positions[lo:hi])))
    if scale < 1 or abs(positions[j] - positions[i]) > 0.4 * scale:
        return None
    t = (positions - (positions[i] + positions[j]) * 0.5) / scale
    if np.ptp(t[nearby]) < 0.8:
        return None
    # Fit the other frames only. Both ends of the suspect step are independent checks.
    basis = np.column_stack((np.ones_like(t), t, t * t))
    x = basis[nearby]
    w = np.exp(-0.4 * np.abs(t[nearby]))
    matrix = (x * w[:, None]).T
    points = coordinates(poses, size)
    coefficients = np.linalg.solve(matrix @ x + np.diag([0, 0, 0.06]), matrix @ points[nearby])
    predicted = basis[[i, j]] @ coefficients
    residual = points[[i, j]] - predicted
    discrepancy = np.linalg.norm(residual[1] - residual[0])
    if not 0.018 <= discrepancy <= 0.10:
        return None
    a, b = np.linalg.norm(residual, axis=1)
    if forward or a < b:
        anchor, target = i, j
    elif a > b:
        anchor, target = j, i
    else:
        return None
    offset = (basis[target] - basis[anchor]) @ coefficients
    if np.linalg.norm(offset[:2]) > 0.06:
        return None
    corrected = poses[anchor].copy()
    corrected[:2] += size * offset[:2]
    u, v = predicted
    angle = np.arctan2(u[2] * v[3] - u[3] * v[2], u[2:] @ v[2:])
    if anchor == j:
        angle = -angle
    if abs(angle) > 0.4:
        return None
    c, s = np.cos(angle), np.sin(angle)
    corrected[2:4] = np.array([[c, -s], [s, c]]) @ corrected[2:4]
    return target, corrected, discrepancy


def repair(poses, images, clips, *, forward=False):
    base = np.array(poses, dtype=float)
    corrected = base.copy()
    size = images[0].width
    for sl in clips:
        block = base[sl]
        if len(block) < 5:
            continue
        progression = travel(images[sl])
        strength = np.zeros(len(block))
        for i in range(len(block) - 1):
            proposal = candidate(block, progression, i, size, forward)
            if proposal is not None:
                target, pose, score = proposal
                if score > strength[target]:
                    corrected[sl][target] = pose
                    strength[target] = score
    return corrected
