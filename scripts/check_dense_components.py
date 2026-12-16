"""Estimate the grip and projected axis contributions by rendering both exchange orders."""

from statistics import mean

import torch

from equipment_fitter.data import save_json
from measure_palm_anatomy import digest, fresh, render
import train_dense_palm as dense
import train_joint_grip as joint
import train_palm_loss as loss


def exchange(pooled, spatial):
    return dict(new_grip=spatial[:2] + pooled[2:], new_axis=pooled[:2] + spatial[2:])


def effects(rows):
    results = {
        name: mean(row[name]["visible"] for row in rows)
        for name in ("pooled", "new_grip", "new_axis", "spatial")
    }
    gain = results["spatial"] - results["pooled"]
    grip = (gain + results["new_grip"] - results["new_axis"]) / 2
    return dict(**results, gain=gain, grip_gain=grip, axis_gain=gain - grip)


def analyze(stage):
    root = dense.OUTPUT / stage
    source = loss if stage == "original" else dense
    dataset = fresh(joint.read(source.CONFIG), source.OUTPUT)
    path = root / "predictions.json"
    frozen = joint.read(path)
    report = joint.read(root / "comparison.json")
    if report["prediction_sha256"] != digest(path):
        raise ValueError("Prediction file changed")
    if stage == "confirmation" and frozen["policy"] != report["policy"]:
        raise ValueError("Selection changed")
    codes = ("original",) if stage == "original" else dense.DATASETS
    records = {}
    for seed, frames in frozen["records"].items():
        for code in codes:
            records[f"{seed}-{code}"] = {
                key: exchange(p["pooled_" + code], p["spatial_" + code]) for key, p in frames.items()
            }
    rows = render(dataset, records, "probe")
    base = {(str(r["seed"]), r["folder"]): r for r in joint.read(root / "frames.json")}
    for row in rows:
        seed, code = row["seed"].split("-")
        r = base[seed, row["folder"]]
        row.update(source=code, pooled=r["pooled_" + code], spatial=r["spatial_" + code], motion=r["motion"])
    save_json(root / "exchange-frames.json", rows)
    result = dict(prediction_sha256=digest(path))
    for code in codes:
        subset = [r for r in rows if r["source"] == code]
        result[code] = dict(
            overall=effects(subset),
            motion={
                k: effects([r for r in subset if r["motion"] == k])
                for k in sorted({r["motion"] for r in subset})
            },
        )
        for method in ("spatial", "pooled"):
            if result[code]["overall"][method] != report["overall"][f"{method}_{code}"]["visible"]:
                raise ValueError("Changed exchange control")
        print(stage, code, result[code]["overall"], flush=True)
    save_json(root / "exchange.json", result)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("original", "confirmation"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    analyze(args.stage)
