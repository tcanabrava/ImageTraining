"""Audit the motion comparison, including the cases where overlap hides grip error."""

import argparse
from math import atan2, degrees
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_bend as study
from measure_consensus import metrics
from measure_context import SOURCES
from measure_palm_anatomy import digest, fresh
from measure_temporal_palm import clip_inputs
import palm_history as hist
from palm_residual import correct
from report_consensus import coverage
from report_bidirectional import check_exports
import measure_wristpair as wrist
import train_wristpair as pair
from report_pause import load
from report_residual import audit_inputs
from report_restart import paired
import train_palm_history as training
from train_joint_grip import read, base_path, image


def frame_deltas(rows, a, b):
    frames = {}
    for r in rows:
        key = r["folder"].rsplit("/", 1)[0]
        frames.setdefault(key, []).append(r)
    if any(len(v) != 2 for v in frames.values()):
        raise ValueError("Incomplete design pairs")

    def delta(pair, key):
        return mean(r[b][key] - r[a][key] for r in pair)

    gains = [(delta(v, "visible"), delta(v, "grip_px")) for v in frames.values()]
    return dict(
        frames=len(gains),
        grip_better=sum(g < 0 for _, g in gains),
        grip_worse=sum(g > 0 for _, g in gains),
        overlap_up_grip_worse=sum(i > 0 and g > 0 for i, g in gains),
        overlap_up_grip_worse_by_2px=sum(i > 0 and g > 2 for i, g in gains),
        overlap_down_grip_better=sum(i < 0 and g < 0 for i, g in gains),
    )


def contrast(a, b):
    return degrees(atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))


def swap_history(data, records, matches):
    """Post hoc sensitivity check. Keep each capped pose, exchange only the added features."""
    features = {}
    for _, paths, grip, axis, clips, entries in clip_inputs(data, pair.OUTPUT / "fresh-test", "studio"):
        for sl in clips:
            keys = [frame[0][0] for frame in entries[sl]]
            poses = [records[k]["poses"]["cap"] for k in keys]
            x = hist.describe(poses, [image(p) for p in paths[sl]], grip, axis)
            features.update(zip(keys, x, strict=True))
    keys = [k for ab in matches for k in ab]
    original = np.stack([features[k] for k in keys])
    capped = np.stack([records[k]["poses"]["cap"] for k in keys])
    models = pair.load_models({})
    targets = {r["folder"]: r["parts"][0]["axes"][0][:2] for r, _ in data[-1]}
    i, j, end = hist.BOUNDARIES[-3:]
    partner = original.reshape(len(matches), 2, -1)[:, ::-1].reshape(original.shape)
    steps = np.arange(i, j).reshape(3, 4)
    results = {}
    for name, block in (
        ("intact", slice(0, 0)),
        ("grip_steps", steps[:, :2].ravel()),
        ("axis_steps", steps[:, 2:].ravel()),
        ("steps", slice(i, j)),
        ("outline", slice(j, end)),
        ("both", slice(i, end)),
    ):
        x = original.copy()
        x[:, block] = partner[:, block]
        fits = correct(capped, hist.predict(models, "paired", x), data[1])
        if name == "intact":
            np.testing.assert_allclose(fits, [records[k]["poses"]["paired"] for k in keys], atol=1e-7, rtol=0)
        results[name] = mean(abs(contrast(p[2:4], targets[k])) for p, k in zip(fits, keys, strict=True))
    return results


def separation(cfg, records):
    """Compare the predicted signed change from A to B with the rig, once per body frame."""
    data = fresh(cfg, pair.OUTPUT)
    root, _, _, pairs = data
    rows = {r["folder"]: r for r, _ in pairs if r["name"] == cfg["designs"][0]}
    references = {r["folder"]: ref["folder"] for r, ref in pairs}
    samples = []
    sequences = {}
    matches = []
    errors = {m: [] for m in wrist.METHODS}
    for key, a in rows.items():
        name = a["clip"]
        if not name.endswith("a"):
            continue
        other = key.replace("/" + name + "-", "/" + name[:-1] + "b-")
        b = rows[other]
        if references[key] != references[other]:
            raise ValueError("Different neutral references")
        truth = contrast(a["parts"][0]["axes"][0][:2], b["parts"][0]["axes"][0][:2])
        same = (
            image(base_path(root, a)).getchannel("A").tobytes()
            == image(base_path(root, b)).getchannel("A").tobytes()
        )
        estimates = {
            m: contrast(records[key]["poses"][m][2:4], records[other]["poses"][m][2:4]) for m in wrist.METHODS
        }
        clip = sequences.setdefault((a["body"], a["view"], name[:-1]), {})
        clip[int(a["pose"].split("-")[-1])] = same
        if same:
            matches.append((key, other))
            for m in wrist.METHODS:
                for item in (a, b):
                    axis = records[item["folder"]]["poses"][m][2:4]
                    errors[m].append(abs(contrast(axis, item["parts"][0]["axes"][0][:2])))
        samples.append((name[:-1], same, truth, estimates))
    if 2 * len(samples) != len(rows):
        raise ValueError("Incomplete paired trajectories")
    result = {}
    for label in ("all", "same", "different", "at_least_5deg", *sorted({k for k, _, _, _ in samples})):
        selected = [
            (t, e)
            for k, same, t, e in samples
            if label in ("all", k, "same" if same else "different")
            or (label == "at_least_5deg" and abs(t) >= 5)
        ]
        if not selected:
            continue
        result[label] = dict(
            n=len(selected),
            true_degrees=mean(abs(t) for t, e in selected),
            methods={
                m: dict(
                    correct_sign=sum(e[m] * t > 0 for t, e in selected),
                    predicted_degrees=mean(abs(e[m]) for t, e in selected),
                    error_degrees=mean(abs((e[m] - t + 180) % 360 - 180) for t, e in selected),
                )
                for m in wrist.METHODS
            },
        )
    identical = {}
    for (body, view, motion), flags in sequences.items():
        phases = [t for t in range(cfg["phases"]) if flags[t]]
        if phases:
            identical[f"{body}/{view}/{motion}"] = phases
    if identical:
        # A predictor using only this frame and the common neutral reference
        # must output one angle for both targets. Apply the triangle inequality.
        result["same"]["frame_only_mae_lower_bound"] = result["same"]["true_degrees"] / 2
        result["same"]["phases"] = identical
        result["same"]["feature_swap_direction_mae"] = swap_history(data, records, matches)
        for m, values in errors.items():
            result["same"]["methods"][m]["direction_mae"] = mean(values)
    return result


def summarize(output, policy, methods):
    test, saved, rows = load(output)
    records = saved["records"]
    expected = sorted(r["folder"] for r, _ in fresh(policy["config"], output)[-1])
    if (
        any(saved["policy"][k] != v for k, v in policy.items())
        or sorted(records) != expected
        or sorted(r["folder"] for r in rows) != expected
        or metrics(rows, methods) != test["scores"]
    ):
        raise ValueError("Inconsistent benchmark")
    train = read(hist.OUTPUT / "training.json")
    if train["train"] != digest(Path(training.__file__)) or train["model"] != policy["model"]:
        raise ValueError("Changed training protocol")
    for name, source in train["sources"].items():
        folder = Path("runs/blender-palm-" + name)
        if source["predictions"] != digest(folder / "fresh-test/predictions.json") or source[
            "manifest"
        ] != digest(folder / "fresh/frames.json"):
            raise ValueError("Changed training data")
    curved = policy["config"]["controls"]
    result = dict(test=test, policy=policy, training=train)
    for name, subset in (
        ("curved", [r for r in rows if r["motion"] in curved]),
        ("linear", [r for r in rows if r["motion"] not in curved]),
        ("last_three", [r for r in rows if int(r["pose"].split("-")[-1]) >= policy["config"]["phases"] - 3]),
    ):
        result[name] = dict(layers=len(subset), scores=metrics(subset, methods))
    for field in ("motion", "view", "body"):
        result[field] = {}
        for name in sorted({r[field] for r in rows}):
            subset = [r for r in rows if r[field] == name]
            result[field][name] = {
                k: {m: s[m] for m in ("visible", "zero", "below_10", "grip_px", "degrees")}
                for k, s in metrics(subset, methods).items()
            }
    result["paired"] = {}
    comparisons = [("static", "history")]
    method = "history"
    if output == pair.OUTPUT:
        method = "paired"
        comparisons = [(k, method) for k in ("history", "broad", "repeat")]
        meta = read(output / "training.json")
        source = meta["source"]
        if (
            meta["model"] != policy["paired"]
            or meta["train"] != digest(Path(pair.__file__))
            or source["predictions"] != digest(hist.OUTPUT / "fresh-test/predictions.json")
            or source["bend_manifest"] != digest(hist.OUTPUT / "fresh/frames.json")
            or source["extra_manifest"] != digest(pair.EXTRA / "fresh/frames.json")
        ):
            raise ValueError("Changed paired training data")
        result["refit"] = meta
        result["separation"] = separation(policy["config"], records)
        result["signs"] = {
            sign: metrics([r for r in rows if r["motion"].endswith(sign)], methods) for sign in ("a", "b")
        }
    for a, b in [("cap", k) for k in methods if k != "cap"] + comparisons:
        result["paired"][a + "_vs_" + b] = dict(**paired(rows, a, b), disagreement=frame_deltas(rows, a, b))
    result["review"] = coverage(rows, records, method)
    result["cases"] = [
        dict(folder=r["folder"], visible={k: r[k]["visible"] for k in methods})
        for r in rows
        if any(r[k]["visible"] == 0 for k in methods)
    ]
    sources = (*SOURCES, ("context", None), *((name, None) for name in training.SOURCES))
    if output == pair.OUTPUT:
        sources = (*sources, ("bend", None), ("counterturn", None))
    result["alpha"] = audit_inputs(sources, output)
    check_exports(output, result, method)
    result["cli"]["over_tolerance"] = export_outliers(output / "fresh-test", records, method)
    return result


def export_outliers(dest, records, method, subdir="cli"):
    outliers = {}
    for path in sorted((dest / subdir).rglob("placements.json")):
        clip = read(path)
        if clip["method"] != method:
            raise ValueError("Unexpected export method")
        for row in clip["frames"]:
            frame = Path(row["frame"]).relative_to(dest / "flat").parent
            key = str(frame / Path(clip["art"]).parent.name)
            delta = np.abs(np.subtract(row["transform"], records[key]["poses"][method]))
            if delta.max() > 0.001:
                outliers[key] = float(delta.max())
    return outliers


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("bend", "wristpair"))
    name = parser.parse_args().study
    if name == "bend":
        report = summarize(hist.OUTPUT, study.protocol(), study.METHODS)
    else:
        report = summarize(pair.OUTPUT, wrist.protocol(), wrist.METHODS)
    save_json(Path(f"docs/benchmarks/blender-palm-{name}.json"), report)
