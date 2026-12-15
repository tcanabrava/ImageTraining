"""Diagnose paired-80 differences by crossing the two frozen predictors' grips and axes."""

from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_palm_anatomy import digest, fresh, render
import palm_features as palm
import train_joint_grip as joint
import train_palm_anatomy as anatomy
from wrist_features import CONFIG, OUTPUT


def cross(records, seed, other):
    result = {}
    for k, row in records[seed].items():
        own = row["paired-80"]
        alternate = records[other][k]["paired-80"]
        result[k] = dict(own=own, swap=alternate[:2] + own[2:], peak_grip=row["peak"][:2] + own[2:])
    return result


def compare(replay):
    cfg = joint.read(CONFIG)
    root = OUTPUT / "replay" if replay else OUTPUT
    dataset = fresh(joint.read(anatomy.CONFIG), anatomy.OUTPUT) if replay else fresh(cfg, OUTPUT)
    path = root / "predictions.json"
    if digest(path) != joint.read(root / "comparison.json")["prediction_sha256"]:
        raise ValueError("Changed predictions")
    records = joint.read(path)["records"]
    a, b = map(str, cfg["seeds"])
    crossed = {a: cross(records, a, b), b: cross(records, b, a)}
    centers = {}
    for seed in (a, b):
        data = palm.extract(dataset, int(seed), True)
        centers[seed] = {
            key: point
            for key, point in zip(
                data["folders"], (data["centers"][data["index"], 0] * dataset[1]).numpy(), strict=True
            )
        }
    rows = render(dataset, crossed, "probe")
    saved = {
        (str(r["seed"]), r["folder"]): r["paired-80"]["visible"] for r in joint.read(root / "frames.json")
    }
    frames = {r["folder"]: r for r, _ in dataset[-1]}
    for r in rows:
        key, seed = r["folder"], r["seed"]
        if abs(r["own"]["visible"] - saved[seed, key]) > 1e-10:
            raise ValueError("Original result changed")
        gt = frames[key]["parts"][0]["origin"][:2]
        r["center_px"] = float(np.linalg.norm(centers[seed][key] - gt))
        r["motion"] = frames[key]["clip"]

    def summary(group):
        result = {name: mean(r[name]["visible"] for r in group) for name in ("own", "swap", "peak_grip")}
        result.update(
            center_px=mean(r["center_px"] for r in group), grip_px=mean(r["own"]["grip_px"] for r in group)
        )
        return result

    save_json(root / "exchange-frames.json", rows)
    result = {seed: summary([r for r in rows if r["seed"] == seed]) for seed in (a, b)}
    print(root, result, flush=True)
    result["motion"] = {
        m: {seed: summary([r for r in rows if r["seed"] == seed and r["motion"] == m]) for seed in (a, b)}
        for m in sorted({r["motion"] for r in rows})
    }
    return result


if __name__ == "__main__":
    torch.set_num_threads(3)
    save_json(OUTPUT / "exchange.json", dict(new=compare(False), replay=compare(True)))
