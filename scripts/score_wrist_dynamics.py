"""Compare acceleration against identical blend and ridge baselines without saving tracks."""

import json
from multiprocessing import get_context
from pathlib import Path
from probe_wrist import read, digest, stamp, surface
from score_joint_refit import study_data, stats, score, banks, paired
from score_wrist_paths import twins
from wrist_dynamics import extend


def summarize(rows, methods):
    result = stats(rows, methods)
    for m in ("blend", "ridge"):
        result["versus_" + m] = {k: paired(rows, m, k) for k in ("acceleration", "selective")}
    return result


def run(frozen, hashes):
    bench = Path("docs/benchmarks/blender-wrist-consensus.json")
    paths = [bench, banks.BASELINE] + [
        Path(f"scripts/{k}.py")
        for k in (
            "wrist_consensus",
            "wrist_paths",
            "wrist_dynamics",
            "score_wrist_dynamics",
            "score_wrist_paths",
            "score_joint_refit",
        )
    ]
    hashes = hashes | {str(p): digest(p) for p in paths}
    inputs = {s: {k: extend(surface(), v) for k, v in c.items()} for s, c in frozen.items()}
    report = dict(hashes=hashes, predictions=stamp(inputs))
    with get_context("spawn").Pool(6, initializer=banks.initialize) as pool:
        for study in ("gripgate", "radial", "reserved", "shoulder", "designs"):
            key = "shoulder" if study == "designs" else study
            clips = inputs[key]
            methods = list(next(iter(clips.values()))["guides"])
            tasks, _ = study_data(study, clips, hashes)
            rows = [r for group in pool.imap(score, tasks) for r in group]
            result = summarize(rows, methods)
            old = read(bench)[study]
            if result["layers"] != old["layers"] or any(
                result["scores"][m] != old["scores"][m] for m in ("jerk", "blend", "ridge")
            ):
                raise ValueError(study)
            pairs = twins(frozen[key])
            if pairs:
                hidden = []
                for r in rows:
                    name, t = r["folder"].rsplit("/", 1)[0].rsplit("-", 1)
                    if name in pairs and 8 <= int(t) < pairs[name][1]:
                        hidden.append(r)
                result["hidden"] = summarize(hidden, methods)
                if result["hidden"]["scores"]["blend"] != old["hidden"]["scores"]["blend"]:
                    raise ValueError("Hidden sample changed")
            result["motions"] = {
                m: stats([r for r in rows if r["motion"] == m], methods)
                for m in sorted({r["motion"] for r in rows})
            }
            if study == "radial":
                result["hook_gap"] = stats(
                    [
                        r
                        for r in rows
                        if r["folder"]
                        in {f"fresh-0/middle/hookreverse-{i}/tapered-longsword" for i in range(4, 11)}
                    ],
                    methods,
                )
            report[study] = result
            print(study, {k: round(v["visible"] * 100, 3) for k, v in result["scores"].items()}, flush=True)
    Path("docs/benchmarks/blender-wrist-dynamics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    from probe_wrist_paths import replay

    run(*replay())
