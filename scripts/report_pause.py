"""Audit the slowdown challenge and retrospectively replay the rule on its development clips."""

from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_consensus import metrics
from measure_context import SOURCES
from measure_palm_anatomy import digest, fresh
from measure_temporal_palm import clip_inputs, scale_marks, score_layers
import measure_pause as pause
import palm_context as ctx
from report_consensus import changes
from report_residual import audit_inputs
from train_joint_grip import image, read


def load(output):
    dest = output / "fresh-test"
    report = read(dest / "comparison.json")
    if (
        digest(dest / "predictions.json") != report["prediction_sha256"]
        or digest(dest / "frames.json") != report["frames_sha256"]
    ):
        raise ValueError("Changed benchmark")
    return report, read(dest / "predictions.json"), read(dest / "frames.json")


def replay():
    dest = ctx.OUTPUT / "fresh-test"
    _, saved, rows = load(ctx.OUTPUT)
    records = saved["records"]
    dataset = fresh(read(ctx.CONFIG), ctx.OUTPUT)
    root, _, _, pairs = dataset
    adjusted = {}
    for _, paths, grip, axis, clips, entries in clip_inputs(dataset, dest, "studio"):
        images = [image(dest / "flat" / p.relative_to(root)) for p in paths]
        estimates = np.stack([records[frame[0][0]]["poses"]["context"] for frame in entries])
        poses = pause.slow_steps(estimates, images, clips)
        for i in np.flatnonzero(np.any(poses != estimates, axis=1)):
            for key, part in entries[i]:
                adjusted[key] = scale_marks(part, axis, grip, dict(pause=poses[i].tolist()))
    banks.initialize()
    by_key = {r["folder"]: r for r in rows}
    for r in rows:
        r["pause"] = r["context"]
    for row, ref in pairs:
        key = row["folder"]
        if key in adjusted:
            (result,) = score_layers((root, dest, row, ref, {"flat": adjusted[key]}))
            by_key[key]["pause"] = result["pause"]
    return dict(
        changed_layers=len(adjusted),
        scores=metrics(rows, ("context", "pause")),
        changes=changes(rows, "context", "pause"),
    )


def report():
    test, saved, rows = load(pause.OUTPUT)
    policy = saved["policy"]
    records = saved["records"]
    if (
        policy["rule"] != digest(Path(pause.__file__))
        or policy["context"] != digest(ctx.MODEL)
        or policy["config"] != read(pause.CONFIG)
        or sorted(records) != sorted(r["folder"] for r in rows)
        or test["scores"] != metrics(rows, pause.METHODS)
    ):
        raise ValueError("Changed pause test")
    affected = []
    for row in rows:
        key = row["folder"]
        poses = records[key]["poses"]
        if poses["pause"] != poses["context"]:
            affected.append(dict(folder=key, **{k: row[k]["visible"] for k in pause.METHODS}))
    report = dict(
        test=test,
        policy=policy,
        affected=affected,
        paired=changes(rows, "context", "pause"),
        retrospective=replay(),
        silhouettes=audit_inputs(SOURCES, pause.OUTPUT),
    )
    report["motion"] = {
        m: metrics([r for r in rows if r["motion"] == m], pause.METHODS) for m in policy["config"]["motions"]
    }
    save_json(Path("docs/benchmarks/blender-palm-pause.json"), report)


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
