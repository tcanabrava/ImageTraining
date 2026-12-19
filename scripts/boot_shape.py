"""Diagnostic shell variants for score_boot_shape. Both use a single neutral outline."""

from itertools import product

import numpy as np

from boot_visibility import bare, visible
from turn_boot import normal_field


def profile(leg, side):
    """Smooth deformations attached to the neutral foot, sole and shaft."""
    x, y, z = leg.xyz.T
    ankle = leg.rest[2]
    sign = 1 - 2 * side
    zero = np.zeros_like(z)

    def vector(a, b, c):
        return np.column_stack(np.broadcast_arrays(a, b, c))

    toe = np.clip((ankle[1] - y - 0.045) / 0.13, 0, 1)
    sole = np.clip((ankle[2] - z) / 0.055, 0, 1)
    shin = np.clip((z - ankle[2]) / 0.16, 0, 1)
    axis = ankle + ((z - ankle[2]) / (leg.rest[1, 2] - ankle[2]))[:, None] * (leg.rest[1] - ankle)
    radial = leg.xyz - axis
    radial /= np.maximum(0.03, np.linalg.norm(radial, axis=1, keepdims=True))
    return np.array(
        [
            normal_field(leg, side),
            vector(sign + zero, zero, zero),
            vector(zero, 1 + zero, zero),
            vector(zero, -toe, zero),
            vector(zero, zero, toe**2),
            vector(zero, zero, -sole),
            radial * shin[:, None],
            vector(np.clip((x - ankle[0]) / 0.045, -1, 1) * (1 - shin), zero, zero),
        ]
    )


def fit(legs, alpha, paint):
    """Return original search, a centered alternative and a deformable shell."""
    rows = np.flatnonzero(alpha.max(1) >= 0.5)
    if not len(rows):
        raise ValueError("Empty boot artwork")
    z = legs[0].rest[2, 2] + (np.mean([l.q[2, 1] for l in legs]) - rows[0]) / np.linalg.norm(legs[0].proj[0])
    cuts = np.clip(z + np.arange(-0.055, 0.046, 0.02), 0.09, 0.45)
    body = bare(legs, np.zeros((2, 4)), 0)
    displacements = [profile(leg, i) for i, leg in enumerate(legs)]
    projections = []
    faces = []
    for leg, basis in zip(legs, displacements):
        screen = np.vstack((leg.proj, np.cross(*leg.proj) / np.linalg.norm(leg.proj[0])))
        projections.append((basis @ screen.T).reshape(len(basis), -1))
        height = leg.xyz[leg.faces, 2].mean(1)
        faces.append([leg.faces[height < cut] for cut in cuts])

    def loss(params):
        cut, *shape = params
        pair = []
        for i in range(2):
            xyz = body[i][0] + (shape @ projections[i]).reshape(-1, 3)
            pair.append((xyz, faces[i][cut], 1))
        return float(((paint(body + pair) - alpha) ** 2).sum())

    def meshes(params):
        cut, *shape = params
        return [
            (leg.prepare(leg.xyz + (shape @ d.reshape(len(d), -1)).reshape(-1, 3)), f[cut])
            for leg, d, f in zip(legs, displacements, faces, strict=True)
        ]

    best = None
    results = {}
    for key, offsets in (("depth", (0.02, 0.04, 0.06)), ("center", (0.0,))):
        for shift, cut, thickness, offset in product(
            (0, -0.02, 0.02), range(6), (0.01, 0.02, 0.03, 0.04), offsets
        ):
            p = [cut, thickness, offset, shift, 0.0, 0.0, 0.0, 0.0, 0.0]
            cost = loss(p)
            if best is None or cost < best[0]:
                best = cost, p
        results[key] = best
    # Coordinate descent on the neutral drawing. Penalize large departures in metres.
    cost, p = best
    for step in (0.03, 0.015, 0.0075):
        for j in (4, 5, 6, 7, 8, 2, 3, 1, 0):
            previous = p
            for sign in (-1, 1):
                trial = previous.copy()
                trial[j] += sign * (1 if j == 0 else step)
                if not (0 <= trial[0] < 6 and 0.01 <= trial[1] <= 0.05 and 0 <= trial[2] <= 0.06):
                    continue
                value = loss(trial) + 400 * sum(x * x for x in trial[4:])
                if value < cost:
                    cost, p = value, trial
    results["flex"] = (loss(p), p)
    return {k: (meshes(p), cost, p) for k, (cost, p) in results.items()}


def project(frames, meshes, paint):
    return np.stack(
        [
            visible(legs, angles, delta, meshes, paint, bare(legs, angles, delta))
            for legs, delta, angles, _ in frames
        ]
    )
