"""Conservative alternatives to the wrist path blend, using only fitted skeletons."""

import numpy as np
from skeleton_fit import HIGH, LOW, Rig
from wrist_paths import blend, propose


def regularized_path(q, info, turn):
    """Fit bounded waves with a quadratic penalty on the offset and amplitude."""
    t = np.arange(len(q)) - turn
    freq = np.linspace(0.5, 2, 61)[:, None] * (2 * np.pi / (len(t) - 1))
    phase = np.vstack((freq * t, freq * abs(t)))
    x = np.stack((np.ones_like(phase), np.sin(phase), np.cos(phase)), axis=-1)
    strong = np.asarray(info) >= 100
    a = x[:, strong]
    y = q[strong, 3]
    # Equivalent to adding three zero-valued observations to each fit.
    penalty = (1.5 / np.array([12, 20, 20])) ** 2
    at = a.transpose(0, 2, 1)
    coef = np.linalg.solve(at @ a + np.diag(penalty), (at @ y)[..., None])
    paths = (x @ coef)[..., 0]
    cost = ((paths[:, strong] - y) ** 2).sum(axis=1) + (coef[..., 0] ** 2) @ penalty
    valid = ((paths >= LOW[3]) & (paths <= HIGH[3])).all(axis=1)
    if not valid.any():
        return None
    return paths[np.argmin(np.where(valid, cost, np.inf))]


def variants(q, info, choices):
    """Compare the swing penalty and conservative updates separately and together."""
    if choices is None:
        return dict(ridge=q, cautious=q, guarded=q)
    poses, decision = choices
    idx = np.array(decision["frames"])
    path = regularized_path(q, info, decision["turn"])
    selected = poses[decision["choice"]][:, 3]
    if path is None:
        path = selected
    # Short gaps have less room for drift in the original jerk fit.
    spans = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    long = np.zeros(len(q), dtype=bool)
    for span in spans:
        if len(span) >= 3:
            long[span] = True
    # The unpenalized reflected fit provides evidence for an abrupt reversal.
    weight = 0.5 if decision["choice"] else 0.25

    def mix(w, mask, scale):
        result = q.copy()
        result[mask, 3] += scale * (w[mask] - q[mask, 3])
        return result

    return dict(
        ridge=mix(path, idx, 0.5), cautious=mix(selected, long, weight), guarded=mix(path, long, weight)
    )


def extend(surface, clip):
    base = clip["jerk"]
    q = np.asarray(base["angles"], dtype=float)
    info = base["wrist_information"]
    choices = propose(q, info)
    mixed = blend(q, *choices) if choices else q
    rig = Rig(surface, (np.asarray(clip["shape"]) - 0.5) / 0.2, clip["camera"])
    guides = dict(jerk=base["guides"])
    for name, angles in dict(blend=mixed, **variants(q, info, choices)).items():
        guides[name] = base["guides"] if np.array_equal(q, angles) else rig.guide(angles).tolist()
    return dict(
        neutral=clip["neutral"],
        guides=guides,
        decision=choices[1] if choices else None,
        bridged=base["bridged"],
    )
