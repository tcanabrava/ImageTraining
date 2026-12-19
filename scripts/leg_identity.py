"""Preserve anatomical side across a fixed-camera sequence of projected legs."""

import numpy as np
from garment_skeleton import skin
from leg_track import path_indices


def anchor_frame(points):
    """Pick a frame where an observer can readily distinguish the two predicted ankles."""
    return int(np.square(points[:, 12] - points[:, 13]).sum(1).argmax())


def link_legs(points, hip_weight=4.0, *, guard_ends=False, depth=False, left_ankle=None, reverse=False):
    """Choose one of two assignments per frame, keeping knees, ankles and toes together."""
    if points.ndim != 3 or points.shape[1:] != (18, 2) or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected a nonempty sequence of finite 18 by 2 projected joints")
    legs = points[:, 10:16].reshape(-1, 3, 2, 2)
    options = np.stack((legs, legs[:, :, ::-1]), axis=1)
    # path_indices integrates angles on its final axis. These are absolute pixel coordinates.
    features = options.reshape(len(points), 2, 12, 1)
    costs = np.zeros((len(points), 2))
    costs[:, 1] = hip_weight * np.square(points[:, 8] - points[:, 9]).sum(1)
    indices = path_indices(features, costs, 1)
    if not costs.any() and indices.sum() * 2 > len(points):
        indices = 1 - indices
    if left_ankle is not None:
        # A click names one of the two paths. It does not move the projected joints.
        frame = anchor_frame(points)
        if np.shape(left_ankle) != (2,) or not np.isfinite(left_ankle).all():
            raise ValueError("Expected finite left ankle x and y")
        ankle = options[frame, indices[frame], 1]
        if np.square(ankle[1] - left_ankle).sum() < np.square(ankle[0] - left_ankle).sum():
            indices = 1 - indices
    elif reverse:
        indices = 1 - indices
    elif depth and len(points) >= 3:
        # A downward view puts the near hip lower on the canvas. A sustained
        # asymmetric pose can reverse this relation at the knees.
        hips = points[:, 8] - points[:, 9]
        dy = hips[:, 1].mean()
        knees = options[np.arange(len(points)), indices, 0]
        knee_dy = (knees[:, 0, 1] - knees[:, 1, 1]).mean()
        if abs(dy) > 0.15 * np.linalg.norm(hips, axis=1).mean() and dy * knee_dy < 0:
            indices = 1 - indices
    if guard_ends and len(points) >= 3:
        # A single endpoint has only one acceleration observation. Require support next to it.
        if left_ankle is None or frame != 0:
            indices[0] &= indices[1]
        if left_ankle is None or frame != len(points) - 1:
            indices[-1] &= indices[-2]
    result = points.copy()
    result[:, 10:16] = options[np.arange(len(points)), indices].reshape(-1, 6, 2)
    return result, indices.astype(bool)


def side_mask(alpha, points, *, left_threshold=0.5):
    """Label foreground pixels using shin and foot weights. Zero is background, 1 left, 2 right."""
    y, x = np.where(alpha >= 128)
    result = np.zeros(alpha.shape, dtype=np.uint8)
    if len(x):
        weights = skin(np.column_stack((x, y)) + 0.5, points, len(alpha), "boots")
        result[y, x] = np.where(weights[:, 10:16:2].sum(1) > left_threshold, 1, 2)
    return result
