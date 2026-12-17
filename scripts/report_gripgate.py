"""Audit grip-only comparisons on identical prefixes and later hidden frames."""

from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_consensus import metrics, score
from measure_context import SOURCES
from measure_mpfb_equipment_variations import project_basis
import measure_gripgate as trial
from measure_palm_anatomy import digest, fresh
from measure_temporal_palm import clip_inputs
import palm_gripgate as gate
import palm_lookahead as look
from report_bend import contrast, export_outliers
from report_bidirectional import check_exports
from report_consensus import coverage
from report_lookahead import compare
from report_pause import load
from report_residual import audit_inputs
from refine_palm import frame, two_mark_source
import train_palm_history as history
import train_palm_gripgate as training
from train_joint_grip import image, read

METHOD = "grip_residual"


def substitute(p, guide):
    """Diagnostic only. Preserve width, shear and the predicted length unless explicitly replaced."""
    origin = guide["origin"][:2]
    axis = np.asarray(guide["axes"][0][:2])
    turn = axis * (np.linalg.norm(p[2:4]) / np.linalg.norm(axis))
    return dict(
        true_grip=[*origin, *p[2:]],
        true_angle=[*p[:2], *turn, *p[4:]],
        true_grip_angle=[*origin, *turn, *p[4:]],
        true_grip_axis=[*origin, *axis, *p[4:]],
    )


def rig_pose(neutral, target):
    """Express the full relative rig projection in the neutral two-mark coordinate system."""
    relative = project_basis(target) @ np.linalg.inv(project_basis(neutral))
    basis = relative @ project_basis(two_mark_source(neutral))
    _, along, side = frame(basis[:, 0])
    return [*target["origin"][:2], *basis[:, 0], basis[:, 1] @ along, basis[:, 1] @ side]


def diagnose(data, keys, records, source):
    selected = [(r, ref) for r, ref in data[-1] if r["folder"] in keys]
    cases = {}
    for r, ref in selected:
        key = r["folder"]
        target = r["parts"][0]
        poses = substitute(records[key]["poses"][METHOD], target)
        poses["geometry_true_angle"] = substitute(records[key]["poses"]["geometry"], target)["true_angle"]
        poses["rig_basis"] = rig_pose(ref["parts"][0], target)
        cases[key] = dict(poses=poses)
    methods = tuple(next(iter(cases.values()))["poses"])
    folder = gate.OUTPUT / "rig-check"
    folder.mkdir(exist_ok=True)
    score(
        (*data[:-1], selected),
        gate.OUTPUT / "fresh-test",
        folder,
        cases,
        dict(diagnostic=True, source=source, script=digest(Path(__file__))),
        methods=methods,
    )
    report = read(folder / "comparison.json")
    rows = read(folder / "frames.json")
    report["designs"] = {
        design: metrics([r for r in rows if r["category"] == design], methods)
        for design in sorted({r["category"] for r in rows})
    }
    return report


def classify(equal, branch):
    """Stop the primary comparison at the first hint of the exit, even if it disappears."""
    if not all(equal[: branch + 1]):
        raise ValueError("Mismatched approaches")
    first = next((i for i, v in enumerate(equal) if not v), None)
    if first is None:
        return [], []
    return list(range(branch + 1, first)), [i for i in range(first + 1, len(equal)) if equal[i]]


def paired_frames(data, cfg):
    exits = {}
    groups = {"hidden": set(), "again": set()}
    truth = {r["folder"]: r["parts"][0] for r, _ in data[-1]}
    for ref, paths, _, _, clips, entries in clip_inputs(data, gate.OUTPUT / "fresh-test", "studio"):
        by_name = {paths[sl.start].parent.name.rsplit("-", 1)[0]: sl for sl in clips}
        for name, left in by_name.items():
            if not name.endswith("reverse"):
                continue
            base = name.removesuffix("reverse")
            right = by_name[base + "continue"]
            equal = [
                image(a).getchannel("A").tobytes() == image(b).getchannel("A").tobytes()
                for a, b in zip(paths[left], paths[right], strict=True)
            ]
            hidden, again = classify(equal, cfg["branch"])
            key = "/".join([ref.parent.parent.parent.name, ref.parent.parent.name, base])
            exits[key] = dict(hidden=hidden, again=again)
            for label, phases in (("hidden", hidden), ("again", again)):
                for t in phases:
                    for (i, _), (j, _) in zip(entries[left.start + t], entries[right.start + t], strict=True):
                        if abs(contrast(truth[i]["axes"][0][:2], truth[j]["axes"][0][:2])) < 1e-6:
                            raise ValueError("Matched exits have the same projected direction")
                        groups[label].update((i, j))
    if (
        len(exits) * 2 != len(cfg["motions"]) * len(cfg["views"]) * len(cfg["profiles"])
        or not groups["hidden"]
    ):
        raise ValueError("Missing exit pairs")
    return exits, groups


def summarize(rows, records, truth):
    keys = [r["folder"] for r in rows if r["category"] == "sword"]
    if len(keys) * 2 != len(rows):
        raise ValueError("Incomplete design pairs")
    target = np.stack([truth[k] for k in keys])
    f = np.stack([records[k]["poses"]["forward"][:2] for k in keys])
    b = np.stack([records[k]["backward_grip"] for k in keys])
    ideal = training.oracle(f, b, target)
    bias = {}
    for m in gate.METHODS:
        estimates = np.stack([records[k]["poses"][m][:2] for k in keys])
        bias[m] = dict(
            mean_target_minus_fit=(target - estimates).mean(0).tolist(),
            closer_than_segment=int((np.linalg.norm(estimates - target, axis=1) < ideal - 1e-6).sum()),
        )
    return dict(
        layers=len(rows),
        scores=metrics(rows, gate.METHODS),
        bias=bias,
        best_blend_grip_px=float(ideal.mean()),
        paired=compare(rows, "lookahead", METHOD),
        geometry_vs_lookahead=compare(rows, "lookahead", "geometry"),
    )


def run():
    output = gate.OUTPUT
    test, saved, rows = load(output)
    records = saved["records"]
    policy = trial.protocol()
    cfg = policy["config"]
    data = fresh(cfg, output)
    truth = {r["folder"]: r["parts"][0]["origin"][:2] for r, _ in data[-1]}
    if (
        any(saved["policy"][k] != v for k, v in policy.items())
        or sorted(truth) != sorted(records)
        or sorted(records) != sorted(r["folder"] for r in rows)
        or test["scores"] != metrics(rows, gate.METHODS)
    ):
        raise ValueError("Changed benchmark")
    for item in records.values():
        poses = item["poses"]
        if any(poses[m][2:] != poses["lookahead"][2:] for m in gate.METHODS):
            raise ValueError("A position method changed the axis or shape")
    train = read(output / "training.json")
    if (
        train["model"] != policy["position"]
        or train["implementation"] != policy["implementation"]
        or train["train"] != digest(Path(training.__file__))
        or train["fusion"] != digest(look.MODEL)
        or train["manifest"] != digest(look.OUTPUT / "fresh/frames.json")
        or train["predictions"] != digest(look.OUTPUT / "fresh-test/predictions.json")
    ):
        raise ValueError("Changed training protocol")
    exits, keys = paired_frames(data, cfg)
    groups = {"all": rows}
    for label, ids in keys.items():
        groups[label] = [r for r in rows if r["folder"] in ids]
    for label in ("all", "hidden"):
        for suffix in ("reverse", "continue"):
            groups[label + "_" + suffix] = [r for r in groups[label] if r["motion"].endswith(suffix)]
        for path in sorted(k.removesuffix("reverse") for k in cfg["motions"] if k.endswith("reverse")):
            groups[label + "_" + path] = [r for r in groups[label] if r["motion"].startswith(path)]
    for view in cfg["views"]:
        groups[view] = [r for r in rows if r["view"] == view]
    for t in sorted({r["pose"].split("-")[-1] for r in groups["hidden"]}):
        groups["hidden_" + t] = [r for r in groups["hidden"] if r["pose"].endswith("-" + t)]
    result = dict(
        policy=policy,
        training=train,
        test=test,
        diagnostic=diagnose(data, keys["hidden"], records, test["prediction_sha256"]),
        exits=exits,
        groups={k: summarize(v, records, truth) for k, v in groups.items() if v},
        review=coverage(rows, records, METHOD),
    )
    sources = (
        *SOURCES,
        ("context", None),
        *((k, None) for k in (*history.SOURCES, "bend", "counterturn", "wristpair", "lookahead")),
    )
    result["alpha"] = audit_inputs(sources, output)
    check_exports(output, result, METHOD)
    result["cli"]["over_tolerance"] = export_outliers(output / "fresh-test", records, METHOD)
    geometry = {}
    check_exports(output, geometry, "geometry", "cli-geometry")
    geometry["cli"]["over_tolerance"] = export_outliers(
        output / "fresh-test", records, "geometry", "cli-geometry"
    )
    result["geometry_exports"] = geometry
    save_json(Path("docs/benchmarks/blender-palm-gripgate.json"), result)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
