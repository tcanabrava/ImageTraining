"""Publish aggregate metrics while keeping per-frame labels, predictions and weights local."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

from equipment_fitter.data import save_json
from measure_palm_anatomy import digest
from measure_palm_loss import COHORTS
import train_dense_palm as dense
import train_joint_grip as joint
import train_palm_loss as loss


def collect(folder):
    report = joint.read(folder / "comparison.json")
    if report["prediction_sha256"] != digest(folder / "predictions.json"):
        raise ValueError(f"Stale scores for {folder}")
    result = {k: report[k] for k in ("observations", "prediction_sha256", "overall", "turn_mae")}
    for k in ("seed", "view", "body", "motion", "category"):
        result[k] = {
            code: {m: stats["visible"] for m, stats in group.items()} for code, group in report[k].items()
        }
    for key in ("paired", "policy", "radius_px", "response"):
        if key in report:
            result[key] = report[key]
    return result


def wins(rows, selected):
    result = {}
    for method in ("baseline", selected):
        scores = [r[method]["visible"] for r in rows]
        result[method] = dict(
            below_10_percent=sum(s < 0.1 for s in scores),
            at_least_50_percent=sum(s >= 0.5 for s in scores),
            minimum=min(scores),
        )

    def change(row):
        return row[selected]["visible"] - row["baseline"]["visible"]

    result.update(better=sum(change(r) > 0 for r in rows), worse=sum(change(r) < 0 for r in rows))
    for label, field in (("clip", "motion"), ("image", "pose")):
        groups = defaultdict(list)
        for row in rows:
            groups[row["body"], row["view"], row[field]].append(change(row))
        least = min(groups, key=lambda key: mean(groups[key]))
        result[label] = dict(
            count=len(groups),
            better=sum(mean(v) > 0 for v in groups.values()),
            worst=least,
            change=mean(groups[least]),
        )
    return result


def report():
    root = dense.OUTPUT
    data = {
        name: collect(root / name) for name in ("schedule", "readout", "original", "expanded", "confirmation")
    }
    winner = data["confirmation"]["policy"]["selected"]
    data["counts"] = wins(joint.read(root / "confirmation/frames.json"), winner)
    data["cli"] = joint.read(root / "confirmation/cli.json")
    if data["cli"]["prediction_sha256"] != digest(root / "confirmation/cli-predictions.json"):
        raise ValueError("CLI predictions changed")
    data["exchange"] = {}
    for stage in ("original", "confirmation"):
        exchange = joint.read(root / stage / "exchange.json")
        if exchange["prediction_sha256"] != data[stage]["prediction_sha256"]:
            raise ValueError("Exchange controls changed")
        data["exchange"][stage] = exchange
    data["replay"] = joint.read(root / "replay/comparison.json")
    for name, r in data["replay"].items():
        if r["prediction_sha256"] != digest(root / "replay" / name / "predictions.json"):
            raise ValueError("Replay predictions changed")
    save_json(Path("docs/benchmarks/blender-palm-dense.json"), data)
    save_json(Path("docs/benchmarks/blender-palm-loss.json"), {c: collect(loss.OUTPUT / c) for c in COHORTS})


if __name__ == "__main__":
    report()
