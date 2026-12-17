"""Measure fixed and adaptive smoothing with identical equipment and visibility."""

import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

from probe_wrist import read, digest, stamp, sources
from score_joint_refit import banks, score, stats, paired, study_data


def describe(rows, clips):
    methods = list(next(iter(clips.values()))["guides"])
    by_clip = {}
    for row in rows:
        key, index = row["folder"].rsplit("/", 1)[0].rsplit("-", 1)
        row["weak"] = clips[key]["information"][int(index)] < 100
        by_clip.setdefault(key, []).append(row)
    if set(by_clip) != set(clips):
        raise ValueError("Unexpected clips")
    data = stats(rows, methods)
    data["clips"] = len(by_clip)
    data["poses"] = sum(len(c["information"]) for c in clips.values())
    data["weak_poses"] = sum(v < 100 for c in clips.values() for v in c["information"])
    data["versus_uniform"] = {}
    for m in methods:
        if m == "uniform":
            continue
        change = {
            k: mean(r[m]["visible"] - r["uniform"]["visible"] for r in group) for k, group in by_clip.items()
        }
        data["versus_uniform"][m] = dict(
            **paired(rows, "uniform", m),
            improved_clips=sum(v > 0 for v in change.values()),
            worse_clips=sum(v < 0 for v in change.values()),
            worst_clip=min(change, key=change.get),
            worst_clip_delta=min(change.values()),
        )
    for k in ("weak", "strong", "gap"):
        subset = [r for r in rows if (r["inside"] if k == "gap" else r["weak"] == (k == "weak"))]
        if subset:
            data[k] = stats(subset, methods)
    data["motions"] = {
        m: stats([r for r in rows if r["motion"] == m], methods) for m in sorted({r["motion"] for r in rows})
    }
    return data


def write(report, name):
    path = Path(f"docs/benchmarks/blender-adaptive-{name}.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def evaluate(frozen, hashes):
    old = Path("docs/benchmarks/blender-joint-refit.json")
    hashes = hashes | {str(p): digest(p) for p in (old, banks.BASELINE, Path("scripts/score_wrist.py"))}
    report = dict(hashes=hashes, predictions=stamp(frozen))
    with get_context("spawn").Pool(7, initializer=banks.initialize) as pool:
        for study in ("gripgate", "reserved", "designs", "shoulder", "radial"):
            clips = frozen["shoulder" if study == "designs" else study]
            tasks, _ = study_data(study, clips, hashes)
            rows = [r for group in pool.imap(score, tasks) for r in group]
            result = describe(rows, clips)
            prev = read(old)[study]
            if result["layers"] != prev["layers"] or result["scores"]["uniform"] != prev["scores"]["uniform"]:
                raise ValueError(f"{study} uniform baseline changed")
            report[study] = result
            print(study, result["scores"], flush=True)
    if any(hashes[p] != h for p, h in sources().items()):
        raise ValueError("Solver changed during replay")
    write(report, "replay")
