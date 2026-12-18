"""Resolve a hidden wrist turn with two motion hypotheses on a fitted skeleton."""

import numpy as np
from skeleton_fit import Rig, HIGH, LOW


def arm_turn(q):
    """Strongest reversal of the shoulder and elbow over two frames on each side."""
    if len(q) < 7:
        return None
    d = q[2:, :3] - q[:-2, :3]
    speed = np.linalg.norm(d, axis=1)
    dot = np.sum(d[2:] * d[:-2], axis=1)
    quality = -dot / np.maximum(speed[2:] * speed[:-2], 1e-12)
    strength = np.where(quality > 0.8, quality * np.minimum(speed[2:], speed[:-2]), 0)
    if strength.max() < np.deg2rad(5):
        return None
    return int(2 + np.argmax(strength))


def wave(t, wrist, observed):
    """Fit a constant plus the first harmonic over a range of candidate periods."""
    best = None
    for cycles in np.linspace(0.5, 2, 61):
        phase = t * (2 * np.pi * cycles / (len(t) - 1))
        x = np.column_stack([np.ones(len(t)), np.sin(phase), np.cos(phase)])
        coef, _, rank, _ = np.linalg.lstsq(x[observed], wrist[observed], rcond=None)
        if rank < 3:
            continue
        path = x @ coef
        if np.any((path < LOW[3]) | (path > HIGH[3])):
            continue
        rms = float(np.mean((path[observed] - wrist[observed]) ** 2) ** 0.5)
        if best is None or rms < best[0]:
            best = (rms, path)
    return best


def propose(q, information):
    """Fit both paths using only high-sensitivity frames. Leave unsupported spans unchanged."""
    turn = arm_turn(q)
    if turn is None:
        return None
    t = np.arange(len(q)) - turn
    observed = np.asarray(information) >= 100
    if min(sum(observed & (t < 0)), sum(observed & (t > 0))) < 3:
        return None
    weak = ~observed
    if not weak.any():
        return None
    w = q[:, 3]
    candidates = [wave(v, w, observed) for v in (t, np.abs(t))]
    if any(c is None for c in candidates):
        return None
    errors, paths = zip(*candidates)
    chosen = int(np.argmin(errors))
    if errors[chosen] > np.deg2rad(2):
        return None
    # Only update weak observations between reliable anchors.
    fill = weak & np.maximum.accumulate(observed) & np.maximum.accumulate(observed[::-1])[::-1]
    if not fill.any():
        return None
    result = []
    for path in paths:
        pose = q.copy()
        pose[fill, 3] = path[fill]
        result.append(pose)
    return result, dict(
        turn=turn, choice=chosen, frames=np.flatnonzero(fill).tolist(), rms_deg=np.degrees(errors).tolist()
    )


def blend(q, paths, decision):
    """Keep the original skeleton and move halfway to the chosen wrist estimate."""
    result = q.copy()
    result[:, 3] = 0.5 * (q[:, 3] + paths[decision["choice"]][:, 3])
    return result


def extend(surface, clip, *, controls=False):
    base = clip["jerk"]
    p = propose(np.asarray(base["angles"]), base["wrist_information"])
    guides = dict(jerk=base["guides"])
    if p is None:
        decision = None
        guides["paths"] = guides["blend"] = base["guides"]
        if controls:
            guides.update(
                smooth=base["guides"],
                bounce=base["guides"],
                reverse_only=base["guides"],
                relaxed=base["guides"],
            )
    else:
        angles, decision = p
        rig = Rig(surface, (np.asarray(clip["shape"]) - 0.5) / 0.2, clip["camera"])
        paths = [rig.guide(q).tolist() for q in angles]
        guides["paths"] = paths[decision["choice"]]
        q = np.array(base["angles"])
        guides["blend"] = rig.guide(blend(q, angles, decision)).tolist()
        if controls:
            q[decision["frames"], 3] *= 0.5
            guides.update(
                smooth=paths[0],
                bounce=paths[1],
                reverse_only=guides["blend"] if decision["choice"] else base["guides"],
                relaxed=rig.guide(q).tolist(),
            )
    return dict(neutral=clip["neutral"], guides=guides, decision=decision, bridged=base["bridged"])
