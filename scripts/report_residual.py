"""Verify predictions and paired measurements for the silhouette residual experiment."""

from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from equipment_fitter.data import save_json
from measure_consensus import metrics
from measure_palm_anatomy import digest
from measure_residual import METHODS, SOURCES
from palm_residual import OUTPUT, load
from report_consensus import changes, coverage
from train_joint_grip import base_path, image, read


def silhouettes(root):
    manifest = read(root / "frames.json")
    return [
        sha256(image(base_path(root, row)).getchannel("A").tobytes()).digest()
        for row in manifest["frames"]
        if not row["reference"] and row["name"] == manifest["config"]["designs"][0]
    ]


def audit_inputs(sources=SOURCES, output=OUTPUT):
    training = set()
    for name, _ in sources:
        training.update(silhouettes(Path(f"runs/blender-palm-{name}/fresh")))
    test = silhouettes(output / "fresh")
    return dict(
        training_unique=len(training),
        test_unique=len(set(test)),
        test_in_training=sum(key in training for key in test),
    )


def report():
    path = OUTPUT / "fresh-test"
    test = read(path / "comparison.json")
    saved = read(path / "predictions.json")
    records = saved["records"]
    hashes = {}
    model = load(hashes)
    if (
        digest(path / "predictions.json") != test["prediction_sha256"]
        or digest(path / "frames.json") != test["frames_sha256"]
        or any(saved["policy"][k] != v for k, v in model["meta"].items())
        or not hashes.items() <= saved["policy"]["hashes"].items()
    ):
        raise ValueError("Changed estimates, scores or model")
    rows = read(path / "frames.json")
    if sorted(r["folder"] for r in rows) != sorted(records) or test["scores"] != metrics(rows, METHODS):
        raise ValueError("Incomplete or inconsistent results")
    if any(v["arc_applied"] and v["poses"]["residual"] != v["poses"]["routed"] for v in records.values()):
        raise ValueError("A forecast changed")
    result = dict(
        training=read(OUTPUT / "training.json"),
        test=test,
        silhouettes=audit_inputs(),
        cli=read(path / "cli.json"),
        replay=read(OUTPUT / "replay/cli.json"),
        routed_replay=read(SOURCES[-1][1].parent / "replay/cli.json"),
        forecast_layers=sum(v["arc_applied"] for v in records.values()),
        review=coverage(rows, records, "residual"),
        versus_routed={k: changes(rows, "routed", k) for k in METHODS if k != "routed"},
    )
    cli = result["cli"]["flat"]
    first = [r["residual"]["visible"] for r in rows if r["body"] == "fresh-0"]
    if cli["n"] != len(first) or cli["max_transform_difference"] > 0.001:
        raise ValueError("Clip exports differ from benchmark")
    result["first_profile_visible"] = mean(first)
    diagnostic = read(path / "diagnostic.json")
    poor = {r["folder"]: r["residual"]["visible"] for r in rows if r["residual"]["visible"] < 0.1}
    if len(diagnostic) != len(poor) or {d["folder"]: d["residual"] for d in diagnostic} != poor:
        raise ValueError("Incomplete low-overlap diagnostic")
    result["diagnostic"] = diagnostic
    result["threshold_crossings"] = {
        k: dict(
            recovered=sum(r["routed"]["visible"] < 0.1 <= r[k]["visible"] for r in rows),
            lost=sum(r[k]["visible"] < 0.1 <= r["routed"]["visible"] for r in rows),
        )
        for k in ("position", "turn", "residual")
    }
    result["percentile_95"] = {
        k: {field: float(np.quantile([r[k][field] for r in rows], 0.95)) for field in ("grip_px", "degrees")}
        for k in ("routed", "residual")
    }
    for field in ("view", "motion", "body", "category"):
        result[field] = {}
        for label in sorted({r[field] for r in rows}):
            subset = [r for r in rows if r[field] == label]
            result[field][label] = {
                k: {key: scores[key] for key in ("visible", "zero", "below_10", "grip_px", "degrees")}
                for k, scores in metrics(subset, ("routed", "residual")).items()
            }
    result["misses"] = [
        dict(folder=r["folder"], routed=r["routed"], residual=r["residual"])
        for r in rows
        if min(r[k]["visible"] for k in ("routed", "residual")) == 0
    ]
    save_json(Path("docs/benchmarks/blender-palm-residual.json"), result)


if __name__ == "__main__":
    report()
