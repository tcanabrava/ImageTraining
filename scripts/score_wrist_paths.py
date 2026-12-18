"""Measure exit trajectories, including the causal bound for indistinguishable inputs."""

import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import numpy as np
from probe_wrist import read, digest, stamp, surface
from score_joint_refit import study_data, stats, score, banks, paired
from wrist_paths import extend


def twins(frozen):
    """Match clips with byte-identical body alpha through the frame being tested."""
    result = {}
    for name, c in frozen.items():
        if not name.endswith("continue"):
            continue
        other = name.removesuffix("continue") + "reverse"
        first = next(
            (i for i, (a, b) in enumerate(zip(c["hashes"], frozen[other]["hashes"], strict=True)) if a != b),
            None,
        )
        if first is not None and first > 8:
            result[name] = (other, first)
            result[other] = (name, first)
    return result


def hidden_data(tasks, clips, pairs):
    # Swapping predictions across identical prefixes measures the effect of replacing
    # only the future body frames with those of the opposite motion.
    axes = {}
    for *_, frames in tasks:
        for r in frames:
            path, design = r["folder"].rsplit("/", 1)
            name, t = path.rsplit("-", 1)
            x = np.asarray(r["parts"][0]["axes"][0][:2])
            axes[name, int(t), design] = x / np.linalg.norm(x)
    limits = {}
    for name, (other, end) in pairs.items():
        c = clips[name]
        for method in ("jerk", "paths", "blend"):
            g = c["guides"][method].copy()
            g[8:end] = clips[other]["guides"][method][8:end]
            c["guides"]["swapped_" + method] = g
    for (name, t, design), x in axes.items():
        if name in pairs and 8 <= t < pairs[name][1]:
            other = pairs[name][0]
            cos = x @ axes[other, t, design]
            limits[f"{name}-{t}/{design}"] = float(np.degrees(np.arccos(np.clip(cos, -1, 1)))) / 2
    return limits


def evaluate(study, frozen, clips, pool, hashes):
    tasks, _ = study_data(study, clips, hashes)
    pairs = twins(frozen)
    limits = hidden_data(tasks, clips, pairs)
    rows = [r for group in pool.imap(score, tasks) for r in group]
    methods = ["jerk", "smooth", "bounce", "paths", "blend", "reverse_only", "relaxed"]
    result = stats(rows, methods)
    result["versus_jerk"] = {m: paired(rows, "jerk", m) for m in ("paths", "blend", "reverse_only")}
    result["clips"] = len(clips)
    result["decisions"] = {k: c["decision"] for k, c in clips.items() if c["decision"]}
    result["motions"] = {
        m: stats([r for r in rows if r["motion"] == m], methods) for m in sorted({r["motion"] for r in rows})
    }
    if limits:
        hidden = [r for r in rows if r["folder"] in limits]
        if len(hidden) != len(limits):
            raise ValueError("Incomplete paired sample")
        result["hidden"] = stats(hidden, [*methods, "swapped_jerk", "swapped_paths", "swapped_blend"])
        result["hidden"].update(
            pairs=len(pairs) // 2,
            causal_bound_deg=mean(limits.values()),
            versus_jerk={m: paired(hidden, "jerk", m) for m in ("paths", "blend", "reverse_only")},
            by_exit={
                suffix: stats([r for r in hidden if r["motion"].endswith(suffix)], methods)
                for suffix in ("continue", "reverse")
            },
        )
    return result


def run(frozen, hashes):
    bench = Path("docs/benchmarks/blender-adaptive-replay.json")
    hashes = hashes | {
        str(p): digest(p)
        for p in (bench, banks.BASELINE, Path("scripts/wrist_paths.py"), Path("scripts/score_wrist_paths.py"))
    }
    inputs = {s: {k: extend(surface(), v, controls=True) for k, v in c.items()} for s, c in frozen.items()}
    report = dict(hashes=hashes, predictions=stamp(inputs))
    with get_context("spawn").Pool(8, initializer=banks.initialize) as pool:
        for study in ("gripgate", "radial", "reserved", "shoulder", "designs"):
            key = "shoulder" if study == "designs" else study
            data = evaluate(study, frozen[key], inputs[key], pool, hashes)
            old = read(bench)[study]
            if data["scores"]["jerk"] != old["scores"]["jerk"] or data["layers"] != old["layers"]:
                raise ValueError(f"{study} jerk baseline changed")
            report[study] = data
            print(study, data["scores"], data.get("hidden", {}).get("scores"), flush=True)
    Path("docs/benchmarks/blender-wrist-paths.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report
