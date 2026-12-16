"""Audit the cross-fitted selection, fresh failures and predicted review burden."""

import argparse
from collections import defaultdict
from pathlib import Path

from equipment_fitter.data import save_json
from measure_consensus import BASELINE, FOLDS, choose, metrics
from measure_palm_anatomy import digest, summary
from palm_consensus import OUTPUT, ROUTING_OUTPUT, ROUTING_CONFIG, load_policy
from report_temporal_palm import compare
import train_joint_grip as joint


def coverage(rows, records, name, *, switched=False):
    """Count a clean frame once, including when both artwork layers missed."""
    frames = defaultdict(list)
    for row in rows:
        key = row["folder"]
        rec = records[key]
        flag = (rec["poses"]["track"] != rec["poses"][BASELINE]) if switched else rec["review"]
        frames[str(Path(key).parent)].append((flag, row[name]["visible"]))
    result = dict(frames=len(frames), flagged=0, misses=0, flagged_misses=0, low=0, flagged_low=0)
    for pairs in frames.values():
        review, values = zip(*pairs)
        if len(set(review)) != 1 or len(review) != 2:
            raise ValueError("Inconsistent decisions or incomplete pair")
        flag = review[0]
        worst = min(values)
        result["flagged"] += flag
        result["misses"] += worst == 0
        result["flagged_misses"] += flag and worst == 0
        result["low"] += worst < 0.1
        result["flagged_low"] += flag and worst < 0.1
    return result


def changes(rows, a, b):
    return dict(
        paired=compare(rows, a, b),
        rescued=sum(r[a]["visible"] == 0 and r[b]["visible"] > 0 for r in rows),
        new_misses=sum(r[b]["visible"] == 0 and r[a]["visible"] > 0 for r in rows),
        rescued_to_10=sum(r[a]["visible"] == 0 and r[b]["visible"] >= 0.1 for r in rows),
    )


def report(route=False):
    policy, reviewer, _ = load_policy()
    selected = policy["selected"]
    if choose(policy["scores"]) != selected:
        raise ValueError("Invalid selection")
    output = ROUTING_OUTPUT if route else OUTPUT
    path = output / "fresh-test"
    test = joint.read(path / "comparison.json")
    frozen = joint.read(path / "predictions.json")
    records = frozen["records"]
    expected = dict(policy, reviewer=reviewer)
    if route:
        expected["routing"] = joint.read(ROUTING_CONFIG)
    if frozen["policy"] != expected:
        raise ValueError("Changed weights or review settings")
    for folder, item in [(OUTPUT / k, policy["source"][k]["fold"]) for k in FOLDS] + [(path, test)]:
        if (
            digest(folder / "predictions.json") != item["prediction_sha256"]
            or digest(folder / "frames.json") != item["frames_sha256"]
        ):
            raise ValueError("Changed fits or measurements")
    rows = joint.read(path / "frames.json")
    if sorted(r["folder"] for r in rows) != sorted(records) or metrics(rows) != test["scores"]:
        raise ValueError("Incomplete or inconsistent results")
    results = dict(
        selection={k: v for k, v in policy.items() if k != "state"},
        selection_sha256=reviewer["selection_sha256"],
        reviewer_sha256=digest(OUTPUT / "reviewer.json"),
        test=test,
        review=coverage(rows, records, selected),
        switch_only=coverage(rows, records, selected, switched=True),
        threshold=reviewer["threshold"],
        against_interior={m: changes(rows, BASELINE, m) for m in test["scores"] if m != BASELINE},
        cli=joint.read(path / "cli.json"),
        replay=joint.read(output / "replay/cli.json"),
    )
    for field in ("view", "body", "motion", "category"):
        groups = {}
        for value in sorted({r[field] for r in rows}):
            subset = [r for r in rows if r[field] == value]
            groups[value] = {
                m: dict(visible=v["visible"], zero=v["zero"], below_10=v["below_10"])
                for m, v in metrics(subset).items()
            }
        results[field] = groups
    changed = [
        r for r in rows if records[r["folder"]]["poses"][BASELINE] != records[r["folder"]]["poses"]["arc"]
    ]
    results["arc_adjustments"] = dict(
        layers=len(changed),
        scores=metrics(changed) if changed else {},
        motions=sorted({r["motion"] for r in changed}),
    )
    if route:
        results["config"] = expected["routing"]
        results["routed_review"] = coverage(rows, records, "routed")
        results["joint_review"] = coverage(rows, records, "joint")
        results["joint_cli"] = joint.read(path / "cli-joint.json")
        results["joint_replay"] = joint.read(output / "replay/cli-joint.json")
        results["against_joint"] = changes(rows, "joint", "routed")
        for r in rows:
            pred = records[r["folder"]]["poses"]
            name = "joint" if pred[BASELINE] == pred["arc"] else "arc"
            if r[name] != r["routed"]:
                raise ValueError("Wrong routed prediction")
    else:
        # Exploratory recombination after inspecting this cohort. No new rendering or model fitting.
        for r in rows:
            pred = records[r["folder"]]["poses"]
            r["routed"] = r["joint" if pred[BASELINE] == pred["arc"] else "arc"]
        results["exploratory_routed"] = dict(
            summary(rows, ["routed"])["routed"],
            below_10=sum(r["routed"]["visible"] < 0.1 for r in rows),
            review=coverage(rows, records, "routed"),
        )
    results["misses"] = [
        dict(
            key=r["folder"],
            review=records[r["folder"]]["review"],
            overlap={m: r[m]["visible"] for m in test["scores"]},
        )
        for r in rows
        if r[selected]["visible"] == 0 or (route and r["routed"]["visible"] == 0)
    ]
    print(results["review"], results["arc_adjustments"]["layers"], flush=True)
    name = "routing" if route else "consensus"
    save_json(Path(f"docs/benchmarks/blender-palm-{name}.json"), results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routed", action="store_true")
    report(parser.parse_args().routed)
