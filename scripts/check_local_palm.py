"""Verify the standalone two-mark command on the confirmation set without target guides."""

from collections import defaultdict
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
from fit_local_palm import fit
import measure_orientation_banks as banks
from measure_palm_anatomy import digest
from palm_projection import OUTPUT
import train_joint_grip as joint


def check():
    root = OUTPUT / "fresh"
    dest = OUTPUT / "confirmation"
    report = joint.read(dest / "comparison.json")
    if report["prediction_sha256"] != digest(dest / "predictions.json"):
        raise ValueError("Frozen poses changed")
    method = report["policy"]["automatic"]
    records = joint.read(dest / "predictions.json")["records"]
    refs = {r["folder"]: r for r in joint.read(root / "frames.json")["frames"] if r["reference"]}
    scores = []
    errors = []
    for seed, frames in records.items():
        by_ref = defaultdict(list)
        for key in frames:
            body, view, _, name = key.split("/")
            by_ref[f"{body}/{view}/neutral/{name}"].append(key)
        for ref, keys in by_ref.items():
            src = refs[ref]["parts"][0]
            grip = src["origin"][:2]
            end = np.add(grip, src["axes"][0][:2]).tolist()
            paths = [(root / key).parent / "base.png" for key in keys]
            out = dest / "cli" / seed / ref
            result = fit(
                (root / ref).parent / "base.png",
                root / ref / "unoccluded.png",
                paths,
                grip,
                end,
                refs[ref]["category"],
                int(seed),
                out,
            )
            if result["method"] != method:
                raise ValueError("Changed two-mark selection")
            for key, row in zip(keys, result["frames"], strict=True):
                expected = frames[key][method]
                errors.append(float(np.abs(np.subtract(row["transform"], expected)).max()))
                target = banks.visible_target(
                    joint.image(root / key / "unoccluded.png"), joint.image(root / key / "matte.png")
                )
                scores.append(banks.silhouette_iou(joint.image(out / row["layer"]), target))
    if len(scores) != report["observations"]:
        raise ValueError("Missing frames")
    metrics = dict(
        method=method,
        count=len(scores),
        visible=mean(scores),
        zero=scores.count(0.0),
        max_transform_change=max(errors),
        over_0_001=sum(e > 0.001 for e in errors),
        benchmark_visible=report["overall"][method]["visible"],
    )
    print(metrics, flush=True)
    save_json(dest / "cli.json", metrics)


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
