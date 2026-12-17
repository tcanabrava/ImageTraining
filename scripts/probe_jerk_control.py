"""Follow-up control. Redistribute the same total jerk penalty evenly within each clip."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from probe_wrist import STUDIES, digest, read, sources, stamp, tracks, solve


def run():
    hashes = sources()
    frozen = {}
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        for study in STUDIES:
            clips, folder, paths = tracks(study)
            hashes.update({str(p): digest(p) for p in paths})
            jobs = {k: pool.submit(solve, k, c, folder, (), method="pooled_jerk") for k, c in clips.items()}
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
