"""Measure full-body palm estimates on flat clips with frozen weights and two neutral marks."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from equipment_fitter.data import save_json
from arm_data import CONFIG, OUTPUT, audit, interior
from arm_fit import proposals, forearm_ratio
import measure_orientation_banks as banks
from measure_palm_anatomy import digest, fresh, summary
from measure_temporal_palm import clip_inputs, scale_marks, score_layers
from report_temporal_palm import compare
import temporal_palm as prior
import train_joint_grip as joint


def infer(dataset, dest, ratio, hashes):
    records = {}
    for source, paths, grip, axis, slices, entries in clip_inputs(dataset, dest, "flat"):
        poses, points, gate = proposals(source, paths, grip, axis, slices, ratio, hashes)
        for i, frame in enumerate(entries):
            shared = {k: v[i] for k, v in poses.items()}
            for folder, part in frame:
                records[folder] = dict(
                    poses=scale_marks(part, axis, grip, shared), points=points[i].tolist(), gate=bool(gate[i])
                )
    if len(records) != len(dataset[-1]):
        raise ValueError("Missing or repeated frames")
    return records


DIAGNOSTICS = ("true_joints", "true_grip", "true_direction", "true_both")


def diagnostic_poses(base, part, joints, ratio):
    grip = part["origin"][:2]
    _, elbow, wrist = joints
    extrapolated = wrist + ratio * (wrist - elbow)
    axis = np.asarray(part["axes"][0][:2])
    direction = axis * (np.linalg.norm(base[2:4]) / np.linalg.norm(axis))
    return dict(
        true_joints=[*extrapolated, *base[2:]],
        true_grip=[*grip, *base[2:]],
        true_direction=[*base[:2], *direction, *base[4:]],
        true_both=[*grip, *direction, *base[4:]],
    )


def score(task):
    root, dest, row, ref, record, ratio = task
    # Counterfactuals use labels only here, after the deployable estimates are on disk.
    grip = row["parts"][0]["origin"][:2]
    joints = np.array(row["landmarks"][:3])
    base = record["poses"]["track"]
    poses = {**record["poses"], **diagnostic_poses(base, row["parts"][0], joints, ratio)}
    (result,) = score_layers((root, dest, row, ref, {"flat": poses}))
    result.update(
        interior=interior(banks.cached(joint.base_path(root, row)), grip),
        gate=record["gate"],
        joint_errors=np.linalg.norm(np.array(record["points"][1:]) - joints, axis=1).tolist(),
    )
    return result


def summarize(rows, methods):
    return dict(
        layers=len(rows),
        gated=sum(r["gate"] for r in rows),
        joint_px=np.mean([r["joint_errors"] for r in rows], axis=0).tolist(),
        scores=summary(rows, methods),
    )


def measure(stage, policy=None):
    dest = OUTPUT / stage
    cfg = joint.read(CONFIG)
    if policy is None:
        dataset = fresh(joint.read(prior.CONFIG), prior.OUTPUT)
        data = torch.load(OUTPUT / "training.pt", map_location="cpu", weights_only=True)
        if data["config"] != cfg:
            raise ValueError("Stale training cache")
        ratio = forearm_ratio(data["points"])
        del data
    else:
        dataset = fresh(cfg, OUTPUT)
        ratio = policy["ratio"]
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    records = infer(dataset, dest, ratio, hashes)
    if policy and (policy["config"] != cfg or policy["hashes"] != hashes):
        raise ValueError("Protocol or model changed")
    path = dest / "predictions.json"
    save_json(path, dict(records=records, config=cfg, hashes=hashes, ratio=ratio, policy=policy))
    sha = digest(path)
    print(stage, "predictions frozen", sha, flush=True)
    root, _, _, pairs = dataset
    tasks = [(root, dest, r, ref, records[r["folder"]], ratio) for r, ref in pairs]
    with get_context("spawn").Pool(6, initializer=banks.initialize) as pool:
        rows = list(pool.imap(score, tasks, chunksize=3))
    save_json(dest / "frames.json", rows)
    methods = [*next(iter(records.values()))["poses"], *DIAGNOSTICS]
    result = dict(prediction_sha256=sha, policy=policy, overall=summarize(rows, methods))
    for k in ("interior", "motion", "category", "view", "body"):
        result[k] = {
            str(v): summarize([r for r in rows if r[k] == v], methods) for v in sorted({r[k] for r in rows})
        }
    save_json(dest / "comparison.json", result)
    for group in (result["overall"], result["interior"]["True"]):
        print(
            stage,
            group["layers"],
            {k: round(v["visible"] * 100, 3) for k, v in group["scores"].items()},
            flush=True,
        )


def select():
    path = OUTPUT / "development/predictions.json"
    frozen = joint.read(path)
    report = joint.read(path.parent / "comparison.json")
    if report["prediction_sha256"] != digest(path) or frozen["config"] != joint.read(CONFIG):
        raise ValueError("Stale development scores")
    for p, h in frozen["hashes"].items():
        if digest(Path(p)) != h:
            raise ValueError("Changed weights")
    # Only candidates emitted by infer() are eligible, including the unchanged tracker.
    scores = {
        k: report["overall"]["scores"][k]["visible"] for k in next(iter(frozen["records"].values()))["poses"]
    }
    policy = dict(
        selected=max(scores, key=scores.get),
        scores=scores,
        development_sha256=digest(path),
        **{k: frozen[k] for k in ("ratio", "hashes", "config")},
    )
    target = OUTPUT / "selection.json"
    if target.exists() and joint.read(target) != policy:
        raise ValueError("Selection already frozen")
    save_json(target, policy)
    print("Selected", policy["selected"], flush=True)
    return policy


def matched_control(rows):
    # Added after selection. The gate uses the *same* original prediction for both models.
    for r in rows:
        if r["fallback_global"] != r["global" if r["gate"] else "track"]:
            raise ValueError("Inconsistent fallback decision")
        r["fallback_global_control"] = r["global_control" if r["gate"] else "track"]
    names = ("fallback_global_control", "fallback_global")
    return dict(
        overall=summary(rows, names),
        interior=summary([r for r in rows if r["interior"]], names),
        paired=compare(rows, *names),
    )


def report(policy):
    benchmark = dict(policy=policy, training=audit())
    for stage in ("development", "confirmation"):
        dest = OUTPUT / stage
        path = dest / "predictions.json"
        frozen = joint.read(path)
        results = joint.read(dest / "comparison.json")
        rows = joint.read(dest / "frames.json")
        sha = digest(path)
        if sha != results["prediction_sha256"] or frozen["hashes"] != policy["hashes"]:
            raise ValueError("Changed predictions")
        if (
            stage == "development"
            and sha != policy["development_sha256"]
            or stage == "confirmation"
            and frozen["policy"] != policy
        ):
            raise ValueError("Changed policy")
        if sorted(r["folder"] for r in rows) != sorted(frozen["records"]):
            raise ValueError("Incomplete scores")
        selected = policy["selected"]
        groups = {}
        for field in ("body", "motion", "category", "view"):
            groups[field] = {
                k: {m: round(v["scores"][m]["visible"], 6) for m in ("track", selected)}
                for k, v in results[field].items()
            }
        benchmark[stage] = dict(
            prediction_sha256=sha,
            overall=results["overall"],
            interior=results["interior"],
            paired=compare(rows, "track", selected),
            arm_vs_grip=compare(rows, "grip_only", "arm_point"),
            post_selection_control=matched_control(rows),
            visible=groups,
        )
    resolution = joint.read(OUTPUT / "resolution/comparison.json")
    if resolution["native_sha256"] != benchmark["confirmation"]["prediction_sha256"] or resolution[
        "prediction_sha256"
    ] != digest(OUTPUT / "resolution/predictions.json"):
        raise ValueError("Stale resolution comparison")
    benchmark["reduced_input"] = resolution
    benchmark["cli"] = dict(
        confirmation=joint.read(OUTPUT / "confirmation/cli.json"),
        replay=joint.read(OUTPUT / "replay/cli.json"),
        previous_replay=joint.read(prior.OUTPUT / "replay/cli.json"),
    )
    save_json(Path("docs/benchmarks/blender-palm-arm.json"), benchmark)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "select", "confirmation", "report"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "development":
        measure(args.stage)
    else:
        policy = select()
        if args.stage == "confirmation":
            measure(args.stage, policy)
        elif args.stage == "report":
            report(policy)
