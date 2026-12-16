"""Diagnose low overlaps by restoring one rig label at a time after the benchmark."""

import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_palm_anatomy import fresh, digest
from measure_temporal_palm import score_layers
from palm_residual import CONFIG, OUTPUT
from train_joint_grip import read


def interventions(pose, part):
    p = np.array(pose, dtype=float)
    grip = part["origin"][:2]
    true_axis = np.array(part["axes"][0][:2])
    length = np.linalg.norm(p[2:4])
    true_length = np.linalg.norm(true_axis)
    turned = true_axis * (length / true_length)
    return dict(
        residual=pose,
        grip=[*grip, *p[2:]],
        angle=[*p[:2], *turned, *p[4:]],
        length=[*p[:2], *(p[2:4] * (true_length / length)), *p[4:]],
        grip_angle=[*grip, *turned, *p[4:]],
        grip_axis=[*grip, *true_axis, *p[4:]],
    )


def main():
    torch.set_num_threads(1)
    dest = OUTPUT / "fresh-test"
    report = read(dest / "comparison.json")
    if (
        digest(dest / "predictions.json") != report["prediction_sha256"]
        or digest(dest / "frames.json") != report["frames_sha256"]
    ):
        raise ValueError("Changed estimates or scores")
    saved = read(dest / "predictions.json")["records"]
    scores = {r["folder"]: r for r in read(dest / "frames.json")}
    root, _, _, pairs = fresh(read(CONFIG), OUTPUT)
    banks.initialize()
    results = []
    for row, ref in pairs:
        key = row["folder"]
        if scores[key]["residual"]["visible"] >= 0.1:
            continue
        poses = interventions(saved[key]["poses"]["residual"], row["parts"][0])
        (result,) = score_layers((root, dest, row, ref, {"flat": poses}))
        if result["residual"] != scores[key]["residual"]:
            raise ValueError("Failed to reproduce original fit")
        results.append(
            dict(
                folder=key,
                routed=scores[key]["routed"]["visible"],
                **{k: result[k]["visible"] for k in poses},
            )
        )
    save_json(dest / "diagnostic.json", results)
    print(len(results), "low overlaps reproduced")


if __name__ == "__main__":
    main()
