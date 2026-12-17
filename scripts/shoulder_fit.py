"""Exploratory shoulder restarts when even the best local elbow proposal fits poorly."""

import numpy as np
from elbow_fit import outline_cost, polish, Rig, Target
from skeleton_fit import LOW, HIGH, refine


def flagged(costs):
    best = np.min(costs, axis=1)
    return np.flatnonzero(best > 2 * np.median(best))


def restart(rig, target, current):
    best = original = outline_cost(rig, target, current)
    choice = current
    # Cover both signs of shoulder pitch and sweep. A hand camouflaged
    # against the torso can pull both angles into the wrong basin.
    for pitch, sweep in ((-20, -20), (-20, 0), (0, -20), (20, 20), (20, 0), (0, 20)):
        for bend in (5, 35):
            q = current.copy()
            q[:2] += np.deg2rad([pitch, sweep])
            q[2:4] = np.deg2rad([bend, 0])
            _, candidate = refine(rig, target, np.clip(q, LOW, HIGH), 18, 14)
            # Restore the frozen torso and other limbs before comparing costs.
            candidate = candidate.copy()
            candidate[4:] = current[4:]
            cost = outline_cost(rig, target, candidate)
            if cost < best:
                best, choice = cost, candidate
    return choice if best < 0.75 * original else current


def fit(surface, base, frames, local, costs):
    rig = Rig(surface, (np.asarray(base["shape"]) - 0.5) / 0.2, base["camera"])
    q = np.array(local["angles"])
    targets = [Target(frame) for frame in frames]
    changed = []
    for i in flagged(costs):
        candidate = restart(rig, targets[i], q[i])
        if not np.array_equal(candidate, q[i]):
            q[i] = candidate
            changed.append(int(i))
    if changed:
        q = polish(rig, targets, q)
    return dict(angles=q.tolist(), guides=rig.guide(q).tolist(), changed=changed)
