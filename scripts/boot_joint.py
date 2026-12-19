"""Experimental joint fit of the neutral view, boot dimensions and moving foot poses."""

from copy import copy
from itertools import product

import numpy as np

import boot_solids
from leg_track import camera


def change_view(legs, correction):
    """Update view angle and scale while preserving the joint reference coordinates."""
    if not np.any(correction):
        return legs
    yaw, elevation, scale = correction
    p = legs[0].proj
    size = np.linalg.norm(p[0])
    azimuth = np.arctan2(p[0, 1], p[0, 0])
    pitch = np.arctan2(-np.dot(p[1, :2], [-p[0, 1], p[0, 0]]) / size, -p[1, 2])
    updated = (1 + scale) * size * camera(azimuth + np.deg2rad(yaw), pitch + np.deg2rad(elevation))
    changed = [copy(l) for l in legs]
    for leg in changed:
        leg.proj = updated
    return changed


def neutral_fit(rest, alpha, bare, paint, initial, *, tune_camera):
    """Use only the neutral body and the reference artwork for the shared parameters."""
    start, lower, upper, step = boot_solids.bounds(rest, alpha)
    zeros = np.zeros((2, 4))
    lower = np.r_[lower, -6.0, -4.0, -0.08]
    upper = np.r_[upper, 6.0, 4.0, 0.08]
    increments = np.r_[step * 0.25, 3.0, 2.0, 0.04]
    cache = {}
    start_row = int(rest[0].q[0, 1] + 8)

    def loss(q):
        correction = q[10:]
        k = tuple(correction)
        if k not in cache:
            legs = change_view(rest, correction)
            pose = boot_solids.bodies(legs, zeros, 0)
            image = np.maximum(*[l.masks(zeros[:1], 3)[0][0] for l in legs])
            cost = np.square((image - bare)[start_row:]).sum()
            cache[k] = pose, cost
        pose, cost = cache[k]
        shape = boot_solids.cover(rest, pose, q[:10], paint)
        return (
            np.square(shape - alpha).sum()
            + cost
            + 0.15 * np.square((q[:10] - start) / step).sum()
            + 0.5 * np.square(correction / increments[10:]).sum()
        )

    best = np.r_[initial, 0.0, 0.0, 0.0]
    score = loss(best)
    for factor in (1, 0.5, 0.25):
        for j in range(13 if tune_camera else 10):
            before = best.copy()
            for sign in (-1, 1):
                trial = before.copy()
                trial[j] += sign * increments[j] * factor
                if lower[j] <= trial[j] <= upper[j]:
                    value = loss(trial)
                    if value < score:
                        best, score = trial, value
    return best[:10], best[10:]


def offsets(leg):
    """Move the foot and taper the correction to zero at the knee."""
    knee, ankle = leg.rest[1:3]
    return np.clip((knee[2] - leg.xyz[:, 2]) / (knee[2] - ankle[2]), 0, 1)


def refine(legs, angles, delta, target):
    """Score paired legs together, allowing a small translation and pitch change at each ankle."""
    # Include the unchanged proposal first for deterministic ties.
    steps = np.array(
        sorted(product((0, -0.65, 0.65), (0, -0.65, 0.65), (0, -7, 7)), key=lambda a: sum(abs(x) for x in a))
    )
    cost = 0.35 * np.square(steps[:, :2]).sum(1) + 0.15 * np.square(steps[:, 2] / 7)
    masks = []
    for leg, angle in zip(legs, angles, strict=True):
        candidates = angle + steps[:, 2, None] * np.array([0, 0, 1, 0])
        points = leg.project(candidates)[0] + delta
        points += offsets(leg)[None, :, None] * steps[:, None, :2]
        masks.append(leg.draw(points, leg.faces, 3))
    row = int(legs[0].q[0, 1] + delta[1] + 8)
    pair = np.maximum(masks[0][:, None, row:], masks[1][None, :, row:])
    error = np.square(pair - target[row:]).sum((2, 3)) + cost[:, None] + cost[None, :]
    return steps[list(np.unravel_index(error.argmin(), error.shape))]


def pose(frame, correction, target, *, adjust):
    original, delta, angles, _ = frame
    legs = change_view(original, correction)
    shifts = refine(legs, angles, delta, target) if adjust else np.zeros((2, 3))
    angles = angles.copy()
    angles[:, 2] += shifts[:, 2]
    body, parts = boot_solids.bodies(legs, angles, delta)
    for leg, (xyz, _, _), (ankle, _, _), change in zip(legs, body, parts, shifts, strict=True):
        xyz[:, :2] += offsets(leg)[:, None] * change[:2]
        ankle[:2] += change[:2]
    return body, parts


def coverage(rest, frames, alpha, paint, *, source, targets, controls=False):
    """Refine the solid branch only. Retain the original shell decision and fallback."""
    original = boot_solids.coverage(rest, frames, alpha, paint, controls=True)
    decision = original["decision"]
    result = {"decision": decision, "selected": original["selected"]}
    if controls:
        result["original"] = original["solid"]
        result["previous"] = original["selected"]
    if decision["chosen"] == "shell" and not controls:
        return result

    initial = original["params"]
    finer, _ = neutral_fit(rest, alpha, source, paint, initial, tune_camera=False)
    zero = np.zeros(3)

    def sequence(change, adjust):
        return [pose(f, change, y, adjust=adjust) for f, y in zip(frames, targets, strict=True)]

    def render(poses, p):
        return np.stack([boot_solids.cover(rest, b, p, paint) for b in poses])

    adjusted = sequence(zero, True)
    fixed = render(adjusted, finer)
    if decision["chosen"] == "solid":
        result["selected"] = fixed
    if controls:
        fitted, correction = neutral_fit(rest, alpha, source, paint, initial, tune_camera=True)
        result["dimensions"] = render(sequence(zero, False), finer)
        result["pose_fit"] = render(adjusted, initial)
        result["fixed"] = fixed
        result["view_fit"] = render(sequence(correction, False), fitted)
        result["joint"] = render(sequence(correction, True), fitted)
        result["correction"] = correction
    return result
