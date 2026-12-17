"""Resolve ambiguous arm configurations by searching for a coherent path through alternative fits."""

import numpy as np
from scipy.spatial import cKDTree

from skeleton_fit import LOW, HIGH, step, Rig, Target

# All angles are radians. The elbow should normally accelerate more slowly
# than a shoulder sweeping through a change in direction.
ACCEL = np.array([85, 85, 850, 420])
SPEED = np.array([0, 0, 28, 12])
ROLL = 5.0


def select(poses, costs):
    """Minimum-cost second-order path. States are pairs of consecutive choices."""
    n, width = costs.shape
    if n == 1:
        return np.array([np.argmin(costs[0])])
    velocity = poses[1:, None, :, :4] - poses[:-1, :, None, :4]
    movement = velocity**2 @ SPEED
    total = costs[0, :, None] + costs[1] + movement[0]
    back = []
    for t in range(2, n):
        accel = velocity[t - 1, None, :, :] - velocity[t - 2, :, :, None]
        options = total[:, :, None] + accel**2 @ ACCEL
        back.append(options.argmin(0))
        total = options.min(0) + costs[t] + movement[t - 1]
    result = np.empty(n, dtype=int)
    result[-2:] = np.unravel_index(total.argmin(), (width, width))
    for t in reversed(range(n - 2)):
        result[t] = back[t][result[t + 1], result[t + 2]]
    return result


def outline_cost(rig, target, q):
    """Penalize contour gaps in both directions. Cap the influence of distant edges."""
    p = rig.surface.contour(rig.pose(q)[0], target.size)[0]
    distance = np.r_[target.tree.query(p)[0], cKDTree(p).query(target.xy)[0]]
    return np.log1p(distance**2).sum() + ROLL * q[3] ** 2


def proposals(rig, target, base):
    # Keep the original estimate, then try folding or opening the arm.
    candidates = [base]
    for bend in (-24, -11, 0, 11, 24):
        q = base.copy()
        q[2] = np.clip(q[2] + np.deg2rad(bend), LOW[2], HIGH[2])
        q[3] = 0
        for i in range(13):
            h, g, _ = step(rig, target, q, max(1.2, 5 * 0.8**i))
            h = h[:4, :4]
            g = g[:4].copy()
            h[3, 3] += ROLL
            g[3] += ROLL * q[3]
            d = np.linalg.solve(h + np.diag(0.005 * h.diagonal() + 12), g)
            q[:4] = np.clip(q[:4] - d / max(1, np.max(abs(d)) / 0.18), LOW[:4], HIGH[:4])
        candidates.append(q)
    return np.array(candidates), np.array([outline_cost(rig, target, q) for q in candidates])


def polish(rig, targets, initial):
    """Use identical continuous refinement after every choice of starting path."""
    q = initial.copy()
    n = len(q)
    diff = np.diff(np.eye(n), axis=0)
    accel = np.diff(diff, axis=0)
    prior = np.kron(accel.T @ accel, np.diag(ACCEL)) + np.kron(diff.T @ diff, np.diag(SPEED))
    k = np.arange(3, 4 * n, 4)
    prior[k, k] += ROLL
    for i in range(16):
        H = prior.copy()
        g = prior @ q[:, :4].ravel()
        for j, target in enumerate(targets):
            h, r, _ = step(rig, target, q[j], max(1.2, 3 * 0.8**i))
            idx = slice(4 * j, 4 * j + 4)
            H[idx, idx] += h[:4, :4] + np.diag(0.001 * h.diagonal()[:4] + 1)
            g[idx] += r[:4]
        d = np.linalg.solve(H, g).reshape(n, 4)
        q[:, :4] = np.clip(
            q[:, :4] - d / np.maximum(1, np.max(abs(d), axis=1, keepdims=True) / 0.2), LOW[:4], HIGH[:4]
        )
    return q


def fit(surface, clip, frames):
    rig = Rig(surface, (np.asarray(clip["shape"]) - 0.5) / 0.2, clip["camera"])
    targets = [Target(frame) for frame in frames]
    base = np.array(clip["estimates"]["regularized"]["angles"])
    pairs = [proposals(rig, t, q) for t, q in zip(targets, base, strict=True)]
    poses, costs = (np.stack(v) for v in zip(*pairs))
    local = costs.argmin(1)
    path = select(poses, costs)
    result = dict(
        choices=dict(local=local.tolist(), path=path.tolist()),
        estimates={},
        candidates=poses[:, :, :4].tolist(),
        costs=costs.tolist(),
    )
    for method, initial in (
        ("polish", base),
        ("local", poses[np.arange(len(base)), local]),
        ("path", poses[np.arange(len(base)), path]),
    ):
        angles = polish(rig, targets, initial)
        result["estimates"][method] = dict(angles=angles.tolist(), guides=rig.guide(angles).tolist())
    return result
