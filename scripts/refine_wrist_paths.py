"""Add experimental wrist trajectories to a saved joint_refit.py --method jerk track."""

import argparse
import json
from pathlib import Path

import numpy as np
from skeleton_fit import Rig, Surface
from wrist_consensus import variants
from wrist_dynamics import estimates as dynamics
from wrist_paths import blend, propose


def refine(clip, surface):
    base = clip["estimates"].get("jerk")
    if base is None:
        raise ValueError("Start with a --method jerk track")
    q = np.asarray(base["angles"], dtype=float)
    info = np.asarray(base["wrist_information"], dtype=float)
    if (
        q.shape != (len(clip["input_hashes"]) - 1, 10)
        or info.shape != (len(q),)
        or not np.isfinite(q).all()
        or not np.isfinite(info).all()
    ):
        raise ValueError("Expected one finite pose and wrist sensitivity per frame")
    rig = Rig(surface, (np.asarray(clip["shape"]) - 0.5) / 0.2, clip["camera"])
    if not np.allclose(rig.guide(q), base["guides"], atol=1e-8, rtol=0):
        raise ValueError("Inconsistent jerk guides")
    choices = propose(q, info)
    decision = None
    selected = mixed = reverse = q
    if choices is not None:
        poses, decision = choices
        selected = poses[decision["choice"]]
        mixed = blend(q, poses, decision)
        if decision["choice"]:
            reverse = mixed
    estimates = clip["estimates"].copy()
    paths = dict(paths=selected, blend=mixed, reverse_only=reverse)
    paths.update(variants(q, info, choices))
    extra = dynamics(q, info)
    paths.update({key: extra[key] for key in ("acceleration", "selective")})
    for name, value in paths.items():
        estimates[name] = dict(angles=value.tolist(), guides=rig.guide(value).tolist(), decision=decision)
    return clip | {"estimates": estimates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    result = refine(json.loads(args.track.read_text()), Surface())
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
