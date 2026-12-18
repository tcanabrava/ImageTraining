"""Fit wrist waves with a discrete acceleration cost and test a separate ambiguity rule."""

import numpy as np
from skeleton_fit import HIGH, LOW, Rig
from wrist_paths import propose, blend
from wrist_consensus import variants


def acceleration_path(q, info, turn, strength=1.0):
    """Fit at 15-frame equivalent spacing with a 3 degree acceleration scale."""
    t = np.arange(len(q)) - turn
    freq = np.linspace(0.5, 2, 61)[:, None] * (2 * np.pi / (len(t) - 1))
    phase = np.vstack((freq * t, freq * abs(t)))
    x = np.stack((np.ones_like(phase), np.sin(phase), np.cos(phase)), axis=-1)
    strong = np.asarray(info) >= 100
    a = x[:, strong]
    y = q[strong, 3]
    # Penalize mean squared angular acceleration, including at the arm turn.
    d2 = np.diff(x, n=2, axis=1) * ((len(t) - 1) / 14) ** 2
    reg = np.diag((1.5 / np.array([12, 20, 20])) ** 2)
    penalty = reg + strength * (1.5 / 3) ** 2 * (d2.transpose(0, 2, 1) @ d2) / d2.shape[1]
    at = a.transpose(0, 2, 1)
    coef = np.linalg.solve(at @ a + penalty, (at @ y)[..., None])
    paths = (x @ coef)[..., 0]
    cost = ((paths[:, strong] - y) ** 2).sum(axis=1) + (coef.transpose(0, 2, 1) @ penalty @ coef)[:, 0, 0]
    valid = ((paths >= LOW[3]) & (paths <= HIGH[3])).all(axis=1)
    if not valid.any():
        return None
    return paths[np.argmin(np.where(valid, cost, np.inf))]


def estimates(q, info):
    choices = propose(q, info)
    mixed = blend(q, *choices) if choices else q
    ridge = variants(q, info, choices)["ridge"]
    out = dict(jerk=q, blend=mixed, ridge=ridge, acceleration=ridge, selective=mixed)
    if choices is None:
        return out
    _, d = choices
    idx = d["frames"]
    path = acceleration_path(q, info, d["turn"])
    if path is not None:
        result = q.copy()
        result[idx, 3] = 0.5 * (q[idx, 3] + path[idx])
        out["acceleration"] = result
    # Change the path only when both families pass the original 2 degree test.
    # Retain short corrections unless the entire clip has only short gaps.
    if not any(len(span) >= 3 for span in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)):
        out["selective"] = q
    elif max(d["rms_deg"]) <= 2:
        out["selective"] = out["acceleration"]
    return out


def extend(surface, clip):
    base = clip["jerk"]
    q = np.asarray(base["angles"], dtype=float)
    rig = Rig(surface, (np.asarray(clip["shape"]) - 0.5) / 0.2, clip["camera"])
    guides = {
        name: base["guides"] if np.array_equal(q, angles) else rig.guide(angles).tolist()
        for name, angles in estimates(q, base["wrist_information"]).items()
    }
    return dict(neutral=clip["neutral"], guides=guides, bridged=base["bridged"])
