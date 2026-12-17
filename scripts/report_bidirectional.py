"""Audit timing experiments, exact mask reuse, time reversal and command exports."""

from pathlib import Path
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
import bidirectional_palm as motion
import measure_bidirectional as trial
import measure_bounded as guard
from measure_consensus import metrics
from measure_context import SOURCES
from measure_palm_anatomy import fresh
import measure_pace as replication
from measure_temporal_palm import clip_inputs
import palm_pace as pace
from report_consensus import changes, coverage
from report_context import export_differences
from report_pause import load
from report_residual import audit_inputs
from train_joint_grip import image, read


def reverse_check(output, config, records, method):
    """Reverse frozen input poses and images together, leaving upstream predictors out of this check."""
    data = fresh(read(config), output)

    def rule(poses, images, clips):
        if method == "bidirectional":
            return motion.repair(poses, images, clips)
        proposed = pace.adapt(poses, images, clips)
        if method == "pace":
            return proposed
        return guard.bounded(poses, motion.repair(poses, images, clips), proposed, clips)

    worst = 0.0
    for _, paths, _, _, clips, entries in clip_inputs(data, output / "fresh-test", "studio"):
        images = [image(p) for p in paths]
        estimates = [records[frame[0][0]]["poses"] for frame in entries]
        direct = np.stack([r["direct"] for r in estimates])
        fitted = np.stack([r[method] for r in estimates])
        for sl in clips:
            backwards = rule(direct[sl][::-1], images[sl][::-1], [slice(None)])[::-1]
            worst = max(worst, float(np.max(np.abs(backwards - fitted[sl]))))
    return worst


def summarize(output, config, policy, methods, method):
    test, saved, rows = load(output)
    records = saved["records"]
    if (
        any(saved["policy"][k] != v for k, v in policy.items())
        or sorted(records) != sorted(r["folder"] for r in rows)
        or test["scores"] != metrics(rows, methods)
    ):
        raise ValueError("Changed benchmark")
    result = dict(
        test=test,
        policy=policy,
        review=coverage(rows, records, method),
        max_reversal_delta=reverse_check(output, config, records, method),
        paired={k: changes(rows, k, method) for k in methods if k != method},
    )
    for field in ("motion", "view", "body", "category"):
        result[field] = {}
        for label in sorted({r[field] for r in rows}):
            subset = [r for r in rows if r[field] == label]
            result[field][label] = {
                k: {m: s[m] for m in ("visible", "zero", "below_10")}
                for k, s in metrics(subset, methods).items()
            }
    reference = {"bounded": "pace", "pace": "bidirectional", "bidirectional": "direct"}[method]
    result["cases"] = []
    for row in rows:
        key = row["folder"]
        poses = records[key]["poses"]
        changed = poses[method] != poses[reference]
        if changed or any(row[k]["visible"] == 0 for k in methods):
            result["cases"].append(
                dict(
                    folder=key,
                    changed=changed,
                    review=records[key]["review"],
                    visible={k: row[k]["visible"] for k in methods},
                )
            )
    return result


def check_exports(output, result, method, subdir="cli"):
    dest = output / "fresh-test"
    _, saved, rows = load(output)
    first = [r[method]["visible"] for r in rows if r["body"] == "fresh-0"]
    cli = read(dest / f"{subdir}.json")["flat"]
    if cli["n"] != len(first) or abs(cli["visible"] - mean(first)) > 0.0001 or cli["zero"] != first.count(0):
        raise ValueError("Changed clip exports")
    result["cli"] = dict(
        **cli,
        benchmark=mean(first),
        within_transform_tolerance=cli["max_transform_difference"] <= 0.001,
        different_pixels=export_differences(dest, saved["records"], method, subdir),
    )
    result["replay"] = read(output / "replay" / f"{subdir}.json")


def primary():
    output = motion.OUTPUT
    result = summarize(output, motion.CONFIG, trial.protocol(), trial.METHODS, "bidirectional")
    result["development"] = read(output / "development.json")
    if result["development"]["policy"] != trial.protocol():
        raise ValueError("Changed correction rule")
    check_exports(output, result, "bidirectional")
    save_json(Path("docs/benchmarks/blender-palm-bidirectional.json"), result)
    print("First study", result["cli"], flush=True)


def secondary():
    result = summarize(
        replication.OUTPUT, replication.CONFIG, replication.protocol(), replication.METHODS, "pace"
    )
    sources = (*SOURCES, ("context", None), ("pause", None), ("bidirectional", None))
    result["alpha"] = audit_inputs(sources, replication.OUTPUT)
    save_json(Path("docs/benchmarks/blender-palm-pace.json"), result)


def replay_guard():
    """Select between the two already rendered layers using only their proposed poses."""
    _, saved, rows = load(replication.OUTPUT)
    data = fresh(read(replication.CONFIG), replication.OUTPUT)
    scores = {r["folder"]: r for r in rows}
    rejected = []
    for _, _, _, _, clips, entries in clip_inputs(data, replication.OUTPUT / "fresh-test", "studio"):
        estimates = [saved["records"][frame[0][0]]["poses"] for frame in entries]
        direct, repaired, proposed = (
            np.stack([r[k] for r in estimates]) for k in ("direct", "bidirectional", "pace")
        )
        adjusted = guard.bounded(direct, repaired, proposed, clips)
        for t, frame in enumerate(entries):
            reject = not np.array_equal(adjusted[t], proposed[t])
            for key, _ in frame:
                if reject:
                    rejected.append(key)
                scores[key]["bounded"] = scores[key]["bidirectional" if reject else "pace"]
    return dict(
        rejected=rejected, scores=metrics(rows, guard.METHODS), paired=changes(rows, "pace", "bounded")
    )


def bounded():
    result = summarize(guard.OUTPUT, guard.CONFIG, guard.protocol(), guard.METHODS, "bounded")
    check_exports(guard.OUTPUT, result, "bounded")
    result["retrospective"] = replay_guard()
    sources = (*SOURCES, ("context", None), ("pause", None), ("bidirectional", None), ("pace", None))
    result["alpha"] = audit_inputs(sources, guard.OUTPUT)
    save_json(Path("docs/benchmarks/blender-palm-bounded.json"), result)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("primary", "secondary", "bounded"))
    torch.set_num_threads(1)
    {"primary": primary, "secondary": secondary, "bounded": bounded}[parser.parse_args().study]()
