"""Calibrate donor sprites without consulting the destination equipment."""

import numpy as np
from PIL import Image

from equipment_fitter.registration import rotation_plateaus, signed
from equipment_fitter.rigid_motion import visible_pixels
from measure_lpc_tool_swing import SEARCH_RADIUS, translation_scores


def register(reference, target, grip):
    if reference.size != target.size or not visible_pixels(reference).any():
        raise ValueError("Expected a nonempty reference on the donor canvas")
    shifts = np.arange(-SEARCH_RADIUS, SEARCH_RADIUS + 1)
    score = translation_scores(target, np.ones(target.size[::-1], bool), shifts, shifts)
    best = 0.0
    poses = []
    for angle in range(-180, 180):
        scores = score(reference.rotate(angle, Image.Resampling.NEAREST, center=grip))
        value = float(scores.max())
        if value <= 0 or value < best:
            continue
        if value > best:
            best, poses = value, []
        poses.extend((int(shifts[x]), int(shifts[y]), signed(angle)) for y, x in np.argwhere(scores == best))
    peaks = rotation_plateaus(poses)
    poses.sort(key=lambda p: (p[2], p[0], p[1]))
    return {
        "iou": best,
        "pose": peaks[0]["pose"],
        "reference": "stand",
        "peaks": peaks,
        "ties": len(poses),
        "first": list(poses[0]),
        "middle": list(poses[len(poses) // 2]),
    }
