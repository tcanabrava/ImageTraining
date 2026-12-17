"""Diagnostic only. Supply known rig data on the reserved set after scoring the blind test."""

from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import torch
from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_consensus import metrics
from measure_temporal_palm import score_layers
from report_elbow import audit, ROOT, trial, read, digest
from report_gripgate import rig_pose, substitute

METHODS = ("true_grip", "true_angle", "true_grip_angle", "true_grip_axis", "rig_basis")


@torch.inference_mode()
def evaluate(task):
    root, dest, row, ref, poses = task
    (result,) = score_layers((root, dest, row, ref, {"flat": poses}))
    key = row["folder"]
    gear = banks.image(root / key / "unoccluded.png")
    matte = banks.image(root / key / "matte.png")
    target = banks.visible_target(gear, matte)
    body = banks.cached(banks.base_path(dest / "flat", row))
    category = row["category"]
    visible = banks.apply_visibility(
        banks.visibility, body, gear, category, banks.CPU, banks.thresholds[category]["threshold"]
    )
    result["untrimmed"] = banks.silhouette_iou(gear, target)
    result["rendered"] = dict(visible=banks.silhouette_iou(visible, target), amodal=1.0)
    return result


def summarize(rows):
    return dict(
        layers=len(rows),
        scores=metrics(rows, (*METHODS, "rendered")),
        untrimmed_iou=mean(r["untrimmed"] for r in rows),
    )


def run():
    report = audit("reserved")
    data = trial.dataset("reserved")
    fits = read(ROOT / "reserved/predictions.json")["records"]
    tasks = []
    for row, ref in data[-1]:
        k = row["folder"]
        target = row["parts"][0]
        poses = substitute(fits[k]["poses"]["path"], target)
        poses["rig_basis"] = rig_pose(ref["parts"][0], target)
        tasks.append((data[0], ROOT / "fresh-test", row, ref, poses))
    with get_context("spawn").Pool(7, initializer=banks.initialize) as pool:
        rows = list(pool.imap(evaluate, tasks, chunksize=4))
    path = ROOT / "diagnostic.json"
    save_json(path, rows)
    result = dict(
        source=report["test"]["prediction_sha256"],
        diagnostic=True,
        script=digest(Path(__file__)),
        frames=digest(path),
        all=summarize(rows),
        designs={m: summarize([r for r in rows if r["category"] == m]) for m in ("sword", "axe")},
    )
    save_json(Path("docs/benchmarks/blender-elbow-diagnostic.json"), result)
    for m, v in result["all"]["scores"].items():
        print(m, v["visible"], v["amodal"], v["below_10"], v["zero"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
