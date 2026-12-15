"""Exploratory routing with a fixed discrepancy threshold and a rig-only comparison."""

from statistics import mean

import numpy as np
import torch

from center_features import CONFIG, OUTPUT
from equipment_fitter.data import save_json
from measure_palm_anatomy import digest, fresh
import palm_features as palm
import train_joint_grip as joint
import wrist_features as wrist


def gate(distance, radius):
    return "shift" if distance >= radius else "plain"


@torch.no_grad()
def compare(replay):
    cfg = joint.read(CONFIG)
    dataset = fresh(joint.read(wrist.CONFIG), wrist.OUTPUT) if replay else fresh(cfg, OUTPUT)
    root = OUTPUT / "replay" if replay else OUTPUT
    if digest(root / "predictions.json") != joint.read(root / "comparison.json")["prediction_sha256"]:
        raise ValueError("Prediction bank changed")
    predictions = joint.read(root / "predictions.json")
    radius = cfg["radii"][0]
    large = cfg["radii"][1] * dataset[1]
    decisions = {}
    for seed in cfg["seeds"]:
        data = palm.extract(dataset, seed, True)
        centers = data["centers"][data["index"], 0]
        avg = data["parent"][data["index"], 0]
        distances = (centers - avg).norm(dim=-1).tolist()
        decisions[str(seed)] = {
            k: dict(choice=gate(d, radius), distance=d)
            for k, d in zip(data["folders"], distances, strict=True)
        }
        for cell, probes in predictions["probes"].items():
            if cell.split("-")[0] == str(seed):
                observed = [probes[k]["center"] for k in data["folders"]]
                np.testing.assert_allclose(centers.numpy() * dataset[1], observed, atol=1e-4, rtol=0)
    save_json(root / "gate-choices.json", decisions)
    rows = joint.read(root / "frames.json")

    def choice(r):
        return decisions[r["encoder"]][r["folder"]]["choice"]

    def summary(select):
        chosen = [r[select(r)] for r in rows]
        return dict(visible=mean(r["visible"] for r in chosen), zero=sum(r["visible"] == 0 for r in chosen))

    routed = [r for r in rows if choice(r) == "shift"]
    hits = sum(r["center_px"] >= large for r in routed)
    return dict(
        threshold=radius,
        observations=len(rows),
        routed=len(routed),
        routed_large=hits,
        large=sum(r["center_px"] >= large for r in rows),
        proxy=summary(choice),
        true_large_only=summary(lambda r: gate(r["center_px"], large)),
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    report = dict(new=compare(False), replay=compare(True))
    print(report)
    save_json(OUTPUT / "gate.json", report)
