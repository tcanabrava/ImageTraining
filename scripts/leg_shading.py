"""Identify the nearer leg at crossings in a fixed, downward-looking camera."""

import numpy as np
from scipy.ndimage import map_coordinates

from leg_identity import link_legs, side_mask


def contrast(points, rgba):
    """Compare RGB intensities along projected bones, excluding background and outer edges."""
    if rgba.shape != (len(points), 96, 96, 4) or rgba.dtype != np.uint8:
        raise ValueError("Expected one 96 by 96 RGBA byte image per pose")
    bones = points[:, 8:14].reshape(-1, 3, 2, 2)
    t = np.linspace(0.15, 0.85, 10)[:, None]
    xy = bones[:, :-1, :, None, :] * (1 - t) + bones[:, 1:, :, None, :] * t
    grid = xy[..., ::-1] - 0.5
    coords = np.stack(
        [
            np.broadcast_to(np.arange(len(points))[:, None, None, None], grid.shape[:-1]),
            grid[..., 0],
            grid[..., 1],
        ]
    )
    gray = rgba[..., :3].mean(axis=-1)
    y = map_coordinates(gray, coords, order=1)
    valid = (map_coordinates(rgba[..., 3], coords, order=1) > 200).all(axis=2)
    distance = np.linalg.norm(xy[:, :, 0] - xy[:, :, 1], axis=-1)
    diff = y[:, :, 0] - y[:, :, 1]
    near = np.sign(points[:, 8, 1] - points[:, 9, 1])

    def vote(mask):
        samples = valid & mask
        return float((diff * near[:, None, None])[samples].mean()) if samples.any() else 0.0

    return dict(
        crossing=vote((distance > 2) & (distance < 9)), open=vote(distance >= 9), all=vote(distance >= 0)
    )


def visible_side(alpha, points, threshold=0.25):
    """Favor the near limb only where both projected limbs support a boot pixel."""
    h = points[8] - points[9]
    if h[1] == 0 or abs(h[1]) < 0.04 * np.linalg.norm(h):
        return side_mask(alpha, points)
    return side_mask(alpha, points, left_threshold=threshold if h[1] > 0 else 1 - threshold)


def orientation(points, rgba):
    """Measure which way the trajectories run before the endpoint rule is applied."""
    path, _ = link_legs(points)
    hips = points[:, 8] - points[:, 9]
    slope = abs(hips[:, 1].mean()) / max(np.linalg.norm(hips, axis=1).mean(), 1e-8)
    scores = contrast(path, rgba)
    return dict(**scores, slope=float(slope))


def shaded_legs(points, rgba):
    evidence = orientation(points, rgba)
    flip = evidence["slope"] > 0.15 and evidence["crossing"] < -5
    corrected, changed = link_legs(points, guard_ends=True, reverse=flip)
    return corrected, changed, dict(**evidence, reversed=flip)
