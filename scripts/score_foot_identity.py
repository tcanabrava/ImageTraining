"""Test whether projected acceleration can identify the feet in a turning clip."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
import json
from pathlib import Path
import tempfile

import numpy as np

from garment_skeleton import rig
from leg_track import rasterizer
from foot_identity import assignments
from moving_legs import estimate
from project_boot_clip import tile
from project_boot_turn import build_body
from score_boot_turn import foot_errors, inputs
from score_garment_skeleton import read
from score_moving_legs import render
from turn_boot import predict

CONFIG = Path("configs/blender-turn-identity.json")


def fit(args):
    root, name, ref, dest, targets = args
    q = rig(read(ref / "joints.json"), 96)
    source = tile(ref / "base.png")[..., 3]
    template = dict(np.load(root / "template.npz"))
    mesh = dict(np.load(root / "body.npz"))
    draw = rasterizer(root / "leg.so")
    original = estimate(template, draw, q, source, targets)["refined"]
    _, points, _ = predict(template, mesh, draw, q, source, targets, {})
    print("Predicted", name, flush=True)
    return name, dest, assignments(points, original)


def evaluate(root):
    jobs = [(root, f"{b}/{v}", refs[0], dest, t) for b, v, refs, dest, t, _ in inputs(root, root)]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        frozen = list(pool.map(fit, jobs))
    stamp = sha256()
    for _, _, models in frozen:
        for p in models.values():
            stamp.update(p.tobytes())
    print("Frozen", stamp.hexdigest(), flush=True)
    clips = {}
    totals = {}
    for name, dest, models in frozen:
        truth = np.stack([rig(read(d / "joints.json"), 96) for d in dest])
        clips[name] = {k: foot_errors(p, truth) for k, p in models.items()}
        for k, p in models.items():
            error = np.linalg.norm((p - truth)[:, 12:16], axis=-1).mean(1)
            totals.setdefault(k, []).extend(error.tolist())
            changed = np.any(p[:, 12:16] != models["turn"][:, 12:16], axis=(1, 2))
            if k in ("smooth", "agreed"):
                clips[name][k]["changed"] = np.flatnonzero(changed).tolist()
    summary = {}
    for k, values in totals.items():
        d = np.array(values) - totals["turn"]
        summary[k] = dict(
            mean=float(np.mean(values)),
            better=int((d < 0).sum()),
            worse=int((d > 0).sum()),
            worst=float(d.max()),
        )
    report = dict(
        frames=len(totals["turn"]),
        scores=summary,
        clips=clips,
        predictions=stamp.hexdigest(),
        hashes={
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in [
                CONFIG,
                Path("scripts/foot_identity.py"),
                Path("scripts/score_foot_identity.py"),
                Path("scripts/score_boot_turn.py"),
                Path("scripts/turn_pose.py"),
                Path("scripts/turn_boot.py"),
                Path("scripts/moving_legs.py"),
                Path("scripts/leg_track.py"),
            ]
        },
    )
    print(summary)
    Path("docs/benchmarks/foot-identity.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        root = Path(work) / "clip"
        render(root, CONFIG)
        build_body(root)
        evaluate(root)
