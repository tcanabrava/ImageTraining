"""Publish paired projection results and verify saved layers in the local mask review."""

from pathlib import Path
from statistics import mean

from check_palm_disagreement import disagreements
from equipment_fitter.data import save_json
from measure_palm_anatomy import digest
from palm_projection import OUTPUT
from palm_review import build
from report_dense_palm import collect, wins
import train_dense_palm as dense
import train_joint_grip as joint


def review_flags(folder, method, size):
    rows = joint.read(folder / "frames.json")
    predictions = joint.read(folder / "predictions.json")["records"]
    points = [
        {str(Path(key).parent): row[method][:2] for key, row in seed.items()} for seed in predictions.values()
    ]
    result = disagreements(*points, size)
    flagged = {r["frame"] for r in result["flagged"]}
    matches = [r[method]["visible"] for r in rows if str(Path(r["folder"]).parent) in flagged]
    result.update(
        observations=len(matches),
        zero=matches.count(0.0),
        below_10_percent=sum(s < 0.1 for s in matches),
        total_zero=sum(r[method]["visible"] == 0 for r in rows),
        total_below_10_percent=sum(r[method]["visible"] < 0.1 for r in rows),
    )
    return result


def report():
    dest = OUTPUT / "confirmation"
    data = {name: collect(OUTPUT / name) for name in ("development", "confirmation")}
    confirmed = data["confirmation"]
    policy = confirmed["policy"]
    if (
        policy != joint.read(OUTPUT / "selection.json")
        or policy["development_sha256"] != data["development"]["prediction_sha256"]
    ):
        raise ValueError("Selected policy changed")
    rows = joint.read(dest / "frames.json")
    if len(rows) != confirmed["observations"]:
        raise ValueError("Incomplete frames")
    for method, scores in confirmed["overall"].items():
        if mean(r[method]["visible"] for r in rows) != scores["visible"]:
            raise ValueError("Inconsistent scores")
    winner = policy["selected"]
    data["counts"] = {k: wins(rows, k) for k in (winner, policy["coordinates"], policy["automatic"])}
    data["ensemble"] = joint.read(dest / "comparison.json")["ensemble"]
    data["cli"] = joint.read(dest / "cli.json")
    if data["cli"]["benchmark_visible"] != confirmed["overall"][policy["automatic"]]["visible"]:
        raise ValueError("Wrong CLI benchmark")
    replay = joint.read(OUTPUT / "diagnosis.json")
    if replay["sha256"] != digest(dense.OUTPUT / "confirmation/predictions.json"):
        raise ValueError("Replay changed")
    data["replay_amodal"] = replay["summary"]
    data["historical"] = joint.read(OUTPUT / "replay/comparison.json")
    for split, scores in data["historical"].items():
        if scores["prediction_sha256"] != digest(OUTPUT / "replay" / split / "predictions.json"):
            raise ValueError("Historical replay changed")
    data["post_hoc_flags"] = {
        name: {m: review_flags(OUTPUT / name, m, size) for m in (winner, policy["automatic"])}
        for name, size in (("confirmation", 576), ("replay/validation", 384))
    }
    data["split"] = joint.read(OUTPUT / "split.json")
    data["perturbation"] = joint.read(OUTPUT / "angles.json")
    save_json(Path("docs/benchmarks/blender-palm-projection.json"), data)
    build(OUTPUT / "fresh", dest, winner, OUTPUT / "review.html", baseline="Spatial model, expanded data")


if __name__ == "__main__":
    report()
