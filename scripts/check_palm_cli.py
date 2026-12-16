"""Reproduce the selected refiner on confirmation frames without target annotations."""

from collections import defaultdict
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_palm_anatomy import digest, fresh, render
from predict_palm import predict
import train_dense_palm as dense
import train_joint_grip as joint


def check():
    folder = dense.OUTPUT / "confirmation"
    report = joint.read(folder / "comparison.json")
    method = report["policy"]["selected"]
    if digest(folder / "predictions.json") != report["prediction_sha256"]:
        raise ValueError("Frozen poses changed")
    root = dense.OUTPUT / "fresh"
    refs = {r["folder"]: r["parts"][0] for r in joint.read(root / "frames.json")["frames"] if r["reference"]}
    records = joint.read(folder / "predictions.json")["records"]
    errors = []
    result = {}
    for seed, frames in records.items():
        by_ref = defaultdict(list)
        for key in frames:
            body, view, _, design = key.split("/")
            by_ref[f"{body}/{view}/neutral/{design}"].append(key)
        result[seed] = {}
        for ref, keys in by_ref.items():
            origin = refs[ref]["origin"][:2]
            end = np.add(origin, refs[ref]["axes"][0][:2]).tolist()
            paths = [(root / key).parent / "base.png" for key in keys]
            pred = predict((root / ref).parent / "base.png", paths, origin, end, method, int(seed))
            for row, key in zip(pred["frames"], keys, strict=True):
                np.testing.assert_allclose(np.linalg.norm(row["direction"]), 1, atol=1e-6)
                pose = np.r_[row["grip"], np.subtract(row["endpoint"], row["grip"])]
                errors.append(float(np.max(np.abs(pose - frames[key][method]))))
                result[seed][key] = dict(cli=pose.tolist())
    print("Maximum coordinate deviation", max(errors), flush=True)
    path = folder / "cli-predictions.json"
    save_json(path, result)
    data = fresh(joint.read(dense.CONFIG), dense.OUTPUT)
    rows = render(data, result, "probe")
    if len(rows) != report["observations"]:
        raise ValueError("Incomplete CLI review")
    measured = dict(
        observations=len(rows),
        prediction_sha256=digest(path),
        maximum_coordinate_change_px=max(errors),
        over_0_001_px=sum(e > 0.001 for e in errors),
        visible=mean(r["cli"]["visible"] for r in rows),
        zero=sum(r["cli"]["visible"] == 0 for r in rows),
    )
    print(measured, flush=True)
    save_json(folder / "cli.json", measured)


if __name__ == "__main__":
    torch.set_num_threads(3)
    check()
