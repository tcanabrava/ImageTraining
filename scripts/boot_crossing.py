"""Diagnose foot association and choose a fallback from estimated leg positions."""

import numpy as np


def ambiguous(reference, corrected, canonical):
    """Treat near contact and reversed ankle order as uncertain."""
    initial = reference[12, 0] - reference[13, 0]
    return any(
        (r[12, 0] - r[13, 0]) * np.sign(initial) <= 0.25 * abs(initial) for r in (corrected, canonical)
    )


def reassign(initial, corrected):
    """Try the toe estimates belonging to the spatially closer initial ankle pair."""
    result = corrected.copy()

    def cost(anchors):
        return np.linalg.norm(corrected[12:14] - anchors, axis=1).sum()

    if cost(initial[12:14][::-1]) < cost(initial[12:14]):
        result[14:16] = initial[14:16][::-1]
    return result
