"""Replay frozen wrist tracks with paired controls for the two changes."""

import json
from multiprocessing import get_context
from pathlib import Path

from probe_wrist import read, digest, stamp, surface
from score_joint_refit import study_data, stats, score, banks, paired
from score_wrist_paths import twins
from wrist_consensus import extend


def summarize(rows, clips, *, count=None):
    methods = list(next(iter(clips.values()))["guides"])
    result = stats(rows, methods)
    result.update(
        clips=len(clips) if count is None else count,
        versus_blend={m: paired(rows, "blend", m) for m in methods if m != "blend"},
        versus_jerk=paired(rows, "jerk", "guarded"),
        motions={
            m: stats([r for r in rows if r["motion"] == m], methods)
            for m in sorted({r["motion"] for r in rows})
        },
    )
    return result


def verify(result, prior):
    for method in ("jerk", "blend"):
        if result["layers"] != prior["layers"] or result["scores"][method] != prior["scores"][method]:
            raise ValueError(f"{method} benchmark changed")


def run(frozen, hashes):
    bench = Path("docs/benchmarks/blender-wrist-paths.json")
    paths = [bench, banks.BASELINE] + [
        Path(f"scripts/{k}.py")
        for k in (
            "wrist_consensus",
            "wrist_paths",
            "score_wrist_consensus",
            "score_wrist_paths",
            "score_joint_refit",
        )
    ]
    hashes = hashes | {str(p): digest(p) for p in paths}
    inputs = {s: {k: extend(surface(), v) for k, v in c.items()} for s, c in frozen.items()}
    report = dict(hashes=hashes, predictions=stamp(inputs))
    with get_context("spawn").Pool(8, initializer=banks.initialize) as pool:
        for study in ("gripgate", "radial", "reserved", "shoulder", "designs"):
            key = "shoulder" if study == "designs" else study
            clips = inputs[key]
            tasks, _ = study_data(study, clips, hashes)
            rows = [r for group in pool.imap(score, tasks) for r in group]
            result = summarize(rows, clips)
            old = read(bench)[study]
            verify(result, old)
            pairs = twins(frozen[key])
            if pairs:
                hidden = []
                for r in rows:
                    name, t = r["folder"].rsplit("/", 1)[0].rsplit("-", 1)
                    if name in pairs and 8 <= int(t) < pairs[name][1]:
                        hidden.append(r)
                result["hidden"] = summarize(hidden, clips, count=len(pairs))
                verify(result["hidden"], old["hidden"])
            report[study] = result
            print(study, {k: round(v["visible"] * 100, 3) for k, v in result["scores"].items()}, flush=True)
    Path("docs/benchmarks/blender-wrist-consensus.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    from probe_wrist_paths import replay

    run(*replay())
