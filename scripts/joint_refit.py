"""Refit the arm or whole skeleton after shoulder retries, using ordered body masks."""

import numpy as np
from elbow_fit import outline_cost, polish
from skeleton_fit import Rig, Target, trajectory, step, LOW, HIGH

METHODS = ("joint", "uniform", "steady", "arm", "smoother")


def intervals(flagged, changed):
    """Interior runs where both endpoints accepted shoulder retries."""
    marked = set(flagged)
    for left, right in zip(changed, changed[1:]):
        if right > left + 1 and all(i in marked for i in range(left + 1, right)):
            yield left, right


def bridge(rig, targets, angles, bounds):
    """Replay the earlier gap rule. Only shoulder and elbow angles seed the retry."""
    if not bounds:
        return angles
    seed = angles.copy()
    for a, b in bounds:
        seed[a + 1 : b, :3] = np.linspace(angles[a, :3], angles[b, :3], b - a + 1)[1:-1]
    proposal = polish(rig, targets, seed)

    def cost(q):
        return sum(outline_cost(rig, t, p) for t, p in zip(targets, q, strict=True))

    return proposal if cost(proposal) < cost(angles) else angles


def fit(surface, clip, frames, *, controls=False, steady=False, method=None):
    """Start from the shoulder track. Keep camera, proportions and bone lengths fixed."""
    if method is not None and (controls or steady or method not in METHODS):
        raise ValueError("Select one refit method or run the benchmark controls")
    method = method or ("steady" if steady else "joint")
    track = clip["estimates"]["shoulder"]
    start = np.array(track["angles"], dtype=float)
    if start.shape != (len(frames), 10) or not len(frames) or not np.isfinite(start).all():
        raise ValueError("Expected ten angles per body frame")
    rig = Rig(surface, (np.asarray(clip["shape"]) - 0.5) / 0.2, clip["camera"])
    targets = [Target(frame) for frame in frames]
    bounds = list(intervals(clip["flagged"], track["changed"]))
    seed = bridge(rig, targets, start, bounds)

    def refine(name):
        if name == "joint":
            return trajectory(rig, targets, seed)
        width = 4 if name in ("arm", "smoother") else 10
        weight = {"arm": 0.2, "smoother": 1.0, "uniform": 1.0, "steady": 20.0}[name]
        return limited(rig, targets, seed, list(range(width)), wrist=weight)

    joint = refine(method)
    result = dict(
        angles=joint.tolist(), guides=rig.guide(joint).tolist(), bridged=bounds if seed is not start else []
    )
    if controls and steady:
        result["controls"] = dict(bridge=rig.guide(seed).tolist())
    elif controls:
        direct = trajectory(rig, targets, start) if seed is not start else joint
        variants = dict(
            bridge=seed,
            arm=refine("arm"),
            smoother=refine("smoother"),
            uniform=refine("uniform"),
            direct=direct,
        )
        result["controls"] = {k: rig.guide(v).tolist() for k, v in variants.items()}
    return result


def limited(rig, targets, initial, active, *, wrist=0.2):
    """Use the trajectory schedule with selectable joints and wrist acceleration weight."""
    q = initial.copy()
    n, width = len(q), len(active)
    d2 = np.diff(np.eye(n), n=2, axis=0)
    prior = np.kron(d2.T @ d2, np.diag([wrist if j == 3 else 1.0 for j in active]))
    for i in range(24):
        h = prior * max(5, 1000 * 0.75**i)
        g = h @ q[:, active].ravel()
        for j, t in enumerate(targets):
            a, b, _ = step(rig, t, q[j], max(1.2, 6 * 0.82**i))
            block = slice(width * j, width * (j + 1))
            h[block, block] += a[np.ix_(active, active)] + np.diag(0.001 * a.diagonal()[active] + 1)
            g[block] += b[active]
        delta = np.linalg.solve(h, g).reshape(n, width)
        q[:, active] = np.clip(
            q[:, active] - delta / np.maximum(1, np.max(abs(delta), axis=1, keepdims=True) / 0.2),
            LOW[active],
            HIGH[active],
        )
    return q


def refit_track(clip, frames, *, method="joint"):
    """Add a selectable fit to one fit_elbow track without modifying earlier estimates."""
    from hashlib import sha256
    from skeleton_fit import Surface

    if [sha256(a.tobytes()).hexdigest() for a in frames] != clip["input_hashes"][1:]:
        raise ValueError("Body silhouettes or frame order changed")
    result = fit(Surface(), clip, frames, method=method)
    return clip | {"estimates": clip["estimates"] | {method: result}}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    from solve_skeleton import alpha

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, required=True)
    parser.add_argument("--frames", nargs="+", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument(
        "--method",
        choices=METHODS,
        default="joint",
        help="Whole body (joint, uniform, steady) or arm only (arm, smoother)",
    )
    choice.add_argument(
        "--steady", action="store_const", const="steady", dest="method", help="Alias for --method steady"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    track = refit_track(
        json.loads(args.track.read_text()), [alpha(f) for f in args.frames], method=args.method
    )
    with args.output.open("x") as f:
        json.dump(track, f, allow_nan=False)
