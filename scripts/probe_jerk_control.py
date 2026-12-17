"""Follow-up control. Redistribute the same total jerk penalty evenly within each clip."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from joint_refit import Rig, Target, bridge, intervals, limited, wrist_information, wrist_penalty, step
from probe_wrist import STUDIES, alpha, digest, read, sources, stamp, surface, tracks


def pooled_jerk(info):
    local = wrist_penalty(info, "jerk")
    d2 = np.diff(np.eye(len(info)), n=2, axis=0)
    d3 = np.diff(d2, axis=0)
    if not len(d3):
        return local
    # Every third-difference row has the same norm, so matching the trace
    # gives the mean coefficient independently of clip length.
    base = d2.T @ d2
    mean = np.trace(local - base) / np.sum(d3**2)
    return base + mean * (d3.T @ d3)


def estimate(name, clip, folder):
    targets = []
    for i, expected in enumerate(clip["input_hashes"][1:]):
        frame = alpha(folder / f"{name}-{i}/base.png")
        if sha256(frame.tobytes()).hexdigest() != expected:
            raise ValueError("Body silhouettes changed")
        targets.append(Target(frame))
    track = clip["estimates"]["shoulder"]
    rig = Rig(surface(), (np.asarray(clip["shape"]) - 0.5) / 0.2, clip["camera"])
    bounds = list(intervals(clip["flagged"], track["changed"]))
    start = np.asarray(track["angles"])
    seed = bridge(rig, targets, start, bounds)
    info = [wrist_information(step(rig, t, p, 1.2)[0]) for t, p in zip(targets, seed, strict=True)]
    angles = limited(rig, targets, seed, list(range(10)), wrist=pooled_jerk(info))
    return dict(
        neutral=clip["neutral"],
        guides=dict(pooled_jerk=rig.guide(angles).tolist()),
        bridged=bounds if seed is not start else [],
        information=info,
    )


def run():
    hashes = sources()
    frozen = {}
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        for study in STUDIES:
            clips, folder, paths = tracks(study)
            hashes.update({str(p): digest(p) for p in paths})
            jobs = {k: pool.submit(estimate, k, c, folder) for k, c in clips.items()}
            frozen[study] = {k: j.result() for k, j in jobs.items()}
            print(study, len(jobs), flush=True)
    from score_wrist import banks, score, stats, study_data, write

    old = Path("docs/benchmarks/blender-adaptive-replay.json")
    baseline = read(old)
    for p in [old, Path("scripts/probe_jerk_control.py"), banks.BASELINE]:
        hashes[str(p)] = digest(p)
    report = dict(predictions=stamp(frozen), hashes=hashes)
    with get_context("spawn").Pool(5, initializer=banks.initialize) as pool:
        for study in ("gripgate", "reserved", "designs", "shoulder", "radial"):
            clips = frozen["shoulder" if study == "designs" else study]
            tasks, _ = study_data(study, clips, hashes)
            rows = [r for group in pool.imap(score, tasks) for r in group]
            expected = baseline[study]
            if (
                len(rows) != expected["layers"]
                or sum(i < 100 for c in clips.values() for i in c["information"]) != expected["weak_poses"]
            ):
                raise ValueError("Different clip sample")
            result = stats(rows, ["pooled_jerk"])
            result["scores"]["jerk"] = expected["scores"]["jerk"]
            report[study] = result
            print(study, result["scores"], flush=True)
    if any(hashes[k] != v for k, v in baseline["hashes"].items() if k in hashes):
        raise ValueError("Different inputs")
    write(report, "jerk-control")


if __name__ == "__main__":
    run()
