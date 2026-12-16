"""Audit the forward, backward and fused fits on exactly matched input prefixes."""

from pathlib import Path
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_consensus import metrics
from measure_context import SOURCES
import measure_lookahead as trial
from measure_palm_anatomy import digest, fresh
from measure_temporal_palm import clip_inputs
import palm_lookahead as look
import probe_palm_lookahead as probe
from report_bend import contrast, export_outliers, frame_deltas
from report_bidirectional import check_exports
from report_consensus import coverage
from report_residual import audit_inputs
from report_restart import paired
from train_joint_grip import image, read
import train_palm_history as history
import train_palm_lookahead as training
import train_wristpair as pair


def load(folder, methods, policy):
    path = look.OUTPUT / folder
    summary = read(path / "comparison.json")
    saved = read(path / "predictions.json")
    rows = read(path / "frames.json")
    if (
        digest(path / "predictions.json") != summary["prediction_sha256"]
        or digest(path / "frames.json") != summary["frames_sha256"]
        or sorted(saved["records"]) != sorted(r["folder"] for r in rows)
        or summary["scores"] != metrics(rows, methods)
        or any(saved["policy"][k] != v for k, v in policy.items())
    ):
        raise ValueError(f"Inconsistent {folder} comparison")
    return summary, saved["records"], rows


def audit_pairs(data, records, hidden, cfg):
    """Match both exits again from rendered body alpha. Verify the two cut predictions coincide."""
    truth = {r["folder"]: r["parts"][0]["axes"][0][:2] for r, _ in data[-1]}
    expect = set()
    observations = []
    for _, paths, _, _, clips, entries in clip_inputs(data, look.OUTPUT / "fresh-test", "studio"):
        names = [paths[sl.start].parent.name.rsplit("-", 1)[0] for sl in clips]
        for left, right, stop in trial.cuts([image(p) for p in paths], clips, names):
            for t in range(7, stop):
                a, b = entries[left.start + t], entries[right.start + t]
                for (i, _), (j, _) in zip(a, b, strict=True):
                    for key in (i, j):
                        expect.add(key)
                        if hidden[key]["first_difference"] != stop or any(
                            hidden[key]["poses"][m] != records[key]["poses"][m] for m in trial.METHODS
                        ):
                            raise ValueError("Inconsistent matched prediction")
                    if any(hidden[i]["poses"][m] != hidden[j]["poses"][m] for m in ("short", "cut")):
                        raise ValueError("Cut predictions saw different inputs")
                    if i.endswith("/" + cfg["designs"][0]):
                        target = contrast(truth[i], truth[j])
                        if abs(target) < 1e-6:
                            raise ValueError("No direction contrast")
                        observed = {
                            m: contrast(hidden[i]["poses"][m][2:4], hidden[j]["poses"][m][2:4])
                            for m in trial.HIDDEN
                        }
                        observations.append((target, observed))
    if expect != set(hidden) or len(expect) != 4 * len(observations):
        raise ValueError("Incomplete hidden cohort")
    gap = mean(abs(v) for v, _ in observations)
    return dict(
        pairs=len(observations),
        target_gap=gap,
        prefix_mae_bound=gap / 2,
        methods={
            m: dict(
                predicted_gap=mean(abs(o[m]) for _, o in observations),
                correct_sign=sum(o[m] * v > 0 for v, o in observations),
                change_error=mean(abs((o[m] - v + 180) % 360 - 180) for v, o in observations),
            )
            for m in trial.HIDDEN
        },
    )


def breakdown(rows, methods, records):
    result = {}
    groups = {"reverses": [], "continues": []}
    for r in rows:
        motion = r["motion"]
        key = "reverses" if motion[-2] == motion[-1] else "continues"
        groups[key].append(r)
        for label in (r["view"], motion[:-2], "phase_" + r["pose"].split("-")[-1]):
            groups.setdefault(label, []).append(r)
    for k, subset in groups.items():
        result[k] = dict(
            layers=len(subset),
            scores=metrics(subset, methods),
            forward_weights=np.mean(
                [records[r["folder"]]["forward_weights"] for r in subset], axis=0
            ).tolist(),
        )
    return result


def compare(rows, a, b):
    return dict(**paired(rows, a, b), disagreement=frame_deltas(rows, a, b))


def report():
    policy = trial.protocol()
    cfg = policy["config"]
    data = fresh(cfg, look.OUTPUT)
    test, records, rows = load("fresh-test", trial.METHODS, policy)
    hidden_test, hidden, selected = load("hidden", trial.HIDDEN, policy)
    lengths, extra, _ = load("horizons", trial.HORIZONS, policy)
    swaps, changed, swap_rows = load(
        "swaps",
        probe.METHODS,
        dict(**policy, source=hidden_test["prediction_sha256"], swaps=digest(Path(probe.__file__))),
    )
    if set(changed) != set(hidden) or any(
        changed[k]["poses"] != probe.swaps(hidden[k]["poses"]) for k in hidden
    ):
        raise ValueError("Component swaps differ from the frozen fits")
    if set(extra) != set(hidden) or any(
        extra[k]["first_difference"] != hidden[k]["first_difference"] for k in hidden
    ):
        raise ValueError("Lookahead windows use different target frames")
    if sorted(records) != sorted(r["folder"] for r, _ in data[-1]):
        raise ValueError("Incomplete cohort")
    train = read(look.OUTPUT / "training.json")
    if (
        train["model"] != policy["model"]
        or train["fusion"] != policy["fusion"]
        or train["training"] != digest(Path(training.__file__))
        or train["paired"] != policy["paired"]
        or train["manifest"] != digest(pair.OUTPUT / "fresh/frames.json")
        or any(digest(Path(path)) != sha for path, sha in train["inputs"].items())
    ):
        raise ValueError("Changed fusion training")
    result = dict(
        policy=policy,
        training=train,
        test=test,
        hidden=hidden_test,
        horizons=lengths,
        post_hoc=swaps,
        post_hoc_groups=breakdown(swap_rows, probe.METHODS, records),
        separation=audit_pairs(data, records, hidden, cfg),
        full_groups=breakdown(rows, trial.METHODS, records),
        hidden_groups=breakdown(selected, trial.HIDDEN, records),
        review=coverage(rows, records, "lookahead"),
    )
    result["full_comparisons"] = {m: compare(rows, m, "lookahead") for m in trial.METHODS[:-1]}
    result["hidden_comparisons"] = {
        m: compare(selected, m, "lookahead") for m in trial.HIDDEN if m != "lookahead"
    }
    result["tracker_only"] = compare(selected, "short", "paired")
    sources = (
        *SOURCES,
        ("context", None),
        *((k, None) for k in (*history.SOURCES, "bend", "counterturn", "wristpair")),
    )
    result["alpha"] = audit_inputs(sources, look.OUTPUT)
    check_exports(look.OUTPUT, result, "lookahead")
    result["cli"]["over_tolerance"] = export_outliers(look.OUTPUT / "fresh-test", records, "lookahead")
    save_json(Path("docs/benchmarks/blender-palm-lookahead.json"), result)


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
