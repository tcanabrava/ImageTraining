"""Audit matched clip prefixes and replay the slowdown correction on its development data."""

import argparse
from pathlib import Path

import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_bounded as prior
import measure_cap as cap
from measure_consensus import metrics
from measure_context import SOURCES
import measure_orientation_banks as banks
from measure_joint_grip import errors
from measure_palm_anatomy import digest, fresh
import measure_restart as study
from measure_temporal_palm import clip_inputs, scale_marks, score_layers
from palm_coast import coast
from report_consensus import changes, coverage
from report_bidirectional import check_exports
from report_pause import load
from report_residual import audit_inputs
from train_joint_grip import image, read


def replay(*, capped=False):
    """Only re-render changed layers from the corresponding development study."""
    source = study if capped else prior
    dest = source.OUTPUT / "fresh-test"
    cfg = read(source.CONFIG)
    data = fresh(cfg, source.OUTPUT)
    baseline, candidate = ("coast", "cap") if capped else ("bounded", "coast")
    names = ("direct_short", "bounded_short") if capped else ("direct", "bounded")
    if capped:
        data = (
            *data[:-1],
            [(r, ref) for r, ref in data[-1] if int(r["pose"].split("-")[-1]) < cfg["prefix"]],
        )
    root, _, _, pairs = data
    _, saved, rows = load(source.OUTPUT)
    records = saved["records"]
    updates = {}
    for _, paths, grip, axis, clips, entries in clip_inputs(data, dest, "studio"):
        images = [image(p) for p in paths]
        estimates = [records[frame[0][0]] for frame in entries]
        direct, base = (np.stack([r["poses"][k] for r in estimates]) for k in names)
        risk = np.array([r["review_score"] for r in estimates])
        fitted = coast(direct, base, images, risk, clips, cap=capped)
        compare = np.stack([r["poses"][baseline] for r in estimates])
        for t in np.flatnonzero(np.any(fitted != compare, axis=1)):
            for key, part in entries[t]:
                updates[key] = scale_marks(part, axis, grip, {candidate: fitted[t].tolist()})
    banks.initialize()
    by_key = {r["folder"]: r for r in rows}
    for r in rows:
        r[candidate] = r[baseline]
    for row, ref in pairs:
        key = row["folder"]
        if key in updates:
            (result,) = score_layers((root, dest, row, ref, {"flat": updates[key]}))
            by_key[key][candidate] = result[candidate]
    report = dict(
        policy=cap.protocol() if capped else study.protocol(),
        changed_layers=len(updates),
        scores=metrics(rows, (baseline, candidate)),
        paired=changes(rows, baseline, candidate),
    )
    save_json((cap.OUTPUT if capped else study.OUTPUT) / "development.json", report)
    print(report["scores"], report["paired"], flush=True)


def paired(rows, a, b):
    return dict(
        **changes(rows, a, b),
        reached_10=sum(r[a]["visible"] < 0.1 <= r[b]["visible"] for r in rows),
        fell_below_10=sum(r[b]["visible"] < 0.1 <= r[a]["visible"] for r in rows),
    )


def continuation_quality(cfg, policy, rows):
    """Use rig labels only here, after the prefix predictions and scores are frozen."""
    path = study.OUTPUT / "fresh-test/continuation.json"
    if digest(path) != policy["continuation"]:
        raise ValueError("Changed continuation")
    estimates = read(path)
    limits = policy["diagnostic_limits"]
    data = fresh(cfg, study.OUTPUT)
    flags = {}
    seen = set()
    for r, _ in data[-1]:
        t = int(r["pose"].split("-")[-1])
        if r["name"] != cfg["designs"][0] or t < cfg["prefix"]:
            continue
        key = r["folder"]
        seen.add(key)
        err = errors(estimates[key][:4], r["parts"][0])
        ok = all(err[m] <= limit for m, limit in limits.items())
        flags.setdefault((r["body"], r["view"], r["clip"]), {})[t] = ok
    if seen != set(estimates):
        raise ValueError("Unexpected continuation frames")
    result = dict(
        sha256=digest(path),
        clips=len(flags),
        frames=len(seen),
        within_limits=sum(sum(values.values()) for values in flags.values()),
    )
    for name, predicate in (
        ("first", lambda v: v[cfg["prefix"]]),
        ("any", lambda v: any(v.values())),
        ("none", lambda v: not any(v.values())),
    ):
        subset = [r for r in rows if predicate(flags[r["body"], r["view"], r["motion"]])]
        result[name] = dict(
            layers=len(subset), paired=paired(subset, "bounded_short", "bounded_long") if subset else None
        )
    return result


def report():
    test, saved, rows = load(study.OUTPUT)
    cfg = read(study.CONFIG)
    n = cfg["prefix"]
    records = saved["records"]
    policy = study.protocol()
    dev = read(study.OUTPUT / "development.json")
    expected = {
        f"fresh-{i}/{v}/{m}-{t}/{design}"
        for i in range(len(cfg["profiles"]))
        for v in cfg["views"]
        for m in cfg["motions"]
        for t in range(n)
        for design in cfg["designs"]
    }
    if (
        dev["policy"] != policy
        or any(saved["policy"][k] != v for k, v in policy.items())
        or set(records) != expected
        or sorted(r["folder"] for r in rows) != sorted(expected)
        or test["scores"] != metrics(rows, study.METHODS)
    ):
        raise ValueError("Changed inputs or incomplete paired predictions")
    comparisons = (
        ("bounded_short", "bounded_long"),
        ("bounded_short", "tracker_only"),
        ("bounded_short", "suffix_only"),
        ("bounded_short", "coast"),
        ("bounded_long", "coast_long"),
        ("grip", "coast"),
        ("full_turn", "coast"),
    )
    result = dict(
        test=test,
        development=dev,
        continuation=continuation_quality(cfg, saved["policy"], rows),
        paired={a + "_vs_" + b: paired(rows, a, b) for a, b in comparisons},
        review=coverage(rows, records, "coast"),
    )
    tail = [r for r in rows if int(r["pose"].split("-")[-1]) >= n - 3]
    result["last_three"] = metrics(tail, study.METHODS)
    for field in ("motion", "view", "body"):
        result[field] = {}
        for name in sorted({r[field] for r in rows}):
            subset = [r for r in rows if r[field] == name]
            result[field][name] = {
                k: {m: s[m] for m in ("visible", "zero", "below_10")}
                for k, s in metrics(subset, study.METHODS).items()
            }
    result["cases"] = []
    for r in rows:
        key = r["folder"]
        poses = records[key]["poses"]
        if poses["coast"] != poses["bounded_short"] or any(r[k]["visible"] == 0 for k in study.METHODS):
            result["cases"].append(
                dict(
                    folder=key,
                    changed=poses["coast"] != poses["bounded_short"],
                    visible={k: r[k]["visible"] for k in study.METHODS},
                )
            )
    sources = (*SOURCES, *((name, None) for name in ("context", "pause", "bidirectional", "pace", "bounded")))
    result["alpha"] = audit_inputs(sources, study.OUTPUT)
    check_exports(study.OUTPUT, result, "coast")
    save_json(Path("docs/benchmarks/blender-palm-restart.json"), result)


def cap_report():
    test, saved, rows = load(cap.OUTPUT)
    policy = cap.protocol()
    dev = read(cap.OUTPUT / "development.json")
    records = saved["records"]
    expected = sorted(r["folder"] for r, _ in fresh(policy["config"], cap.OUTPUT)[-1])
    if (
        dev["policy"] != policy
        or any(saved["policy"][k] != v for k, v in policy.items())
        or sorted(records) != expected
        or sorted(r["folder"] for r in rows) != expected
        or test["scores"] != metrics(rows, cap.METHODS)
    ):
        raise ValueError("Changed cap benchmark")
    result = dict(
        test=test,
        development=dev,
        review=coverage(rows, records, "cap"),
        min_visible=min(r["cap"]["visible"] for r in rows),
        paired={
            a + "_vs_" + b: paired(rows, a, b)
            for a, b in (("bounded", "coast"), ("bounded", "cap"), ("coast", "cap"))
        },
        motion={
            k: metrics([r for r in rows if r["motion"] == k], cap.METHODS)
            for k in policy["config"]["motions"]
        },
    )
    result["cases"] = []
    for r in rows:
        key = r["folder"]
        poses = records[key]["poses"]
        if (
            poses["bounded"] != poses["cap"]
            or poses["coast"] != poses["cap"]
            or any(r[k]["visible"] == 0 for k in cap.METHODS)
        ):
            result["cases"].append(
                dict(
                    folder=key,
                    changed=poses["coast"] != poses["cap"],
                    visible={k: r[k]["visible"] for k in cap.METHODS},
                    grip_px={k: r[k]["grip_px"] for k in cap.METHODS},
                )
            )
    sources = (
        *SOURCES,
        *((name, None) for name in ("context", "pause", "bidirectional", "pace", "bounded", "restart")),
    )
    result["alpha"] = audit_inputs(sources, cap.OUTPUT)
    check_exports(cap.OUTPUT, result, "cap")
    save_json(Path("docs/benchmarks/blender-palm-cap.json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "report", "cap"))
    torch.set_num_threads(1)
    stage = parser.parse_args().stage
    if stage == "cap":
        replay(capped=True)
        cap_report()
    elif stage == "replay":
        replay()
    else:
        report()
