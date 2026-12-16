"""Counterfactual substitutions on the previous spatial confirmation frames (now a replay)."""

from multiprocessing import get_context
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_mpfb_equipment_variations import project_basis
from measure_palm_anatomy import digest, fresh
import train_dense_palm as dense
import train_joint_grip as joint
from palm_projection import OUTPUT
from refine_palm import frame, guide

REPLAY = dense.OUTPUT / "confirmation"


def components(part):
    a, b = project_basis(part).T
    length, along, side = frame(a)
    return length, along, b @ along, b @ side


def swaps(prior, target, source, pose):
    grip = pose[:2]
    true_grip = target["origin"][:2]
    fitted = banks.guide_for(prior, pose)
    l, d, s, w = components(fitted)
    tl, td, ts, tw = components(target)
    rl, _, rs, rw = components(source)
    return dict(
        spatial=fitted,
        grip=guide(true_grip, l, d, s, w),
        direction=guide(grip, l, td, s, w),
        length=guide(grip, tl, d, s, w),
        shear=guide(grip, l, d, ts, w),
        width=guide(grip, l, d, s, tw),
        cross=guide(grip, l, d, ts, tw),
        points=guide(true_grip, tl, td, s, w),
        axis=guide(grip, tl, td, s, w),
        rig=target,
        parallel=guide(grip, l, d, rs * l / rl, rw),
    )


@torch.inference_mode()
def score(task):
    root, size, scale, row, ref, poses = task
    key = row["folder"]
    art = banks.cached(root / ref["folder"] / "unoccluded.png")
    full = banks.image(root / key / "unoccluded.png")
    (prior,) = banks.target_guides(banks.placement, root, row, ref, size, scale, banks.CPU)
    source = ref["parts"][0]
    rows = []
    for seed, pose in poses.items():
        options = swaps(prior, row["parts"][0], source, pose)
        result = {
            k: banks.silhouette_iou(banks.affine_fit(art, source, part), full) for k, part in options.items()
        }
        rows.append(dict(folder=key, seed=int(seed), category=row["category"], scores=result))
    return rows


def run():
    dataset = fresh(joint.read(dense.CONFIG), dense.OUTPUT)
    root, size, scale, pairs = dataset
    path = REPLAY / "predictions.json"
    if digest(path) != joint.read(REPLAY / "comparison.json")["prediction_sha256"]:
        raise ValueError("Replay changed")
    records = joint.read(path)["records"]
    tasks = [
        (
            root,
            size,
            scale,
            r,
            ref,
            {s: items[r["folder"]]["spatial_expanded"] for s, items in records.items()},
        )
        for r, ref in pairs
    ]
    with get_context("spawn").Pool(6, initializer=banks.initialize) as pool:
        rows = [r for group in pool.imap(score, tasks, chunksize=4) for r in group]
    old = {
        (r["folder"], r["seed"]): r["spatial_expanded"]["amodal"] for r in joint.read(REPLAY / "frames.json")
    }
    if len(rows) != len(old) or any(r["scores"]["spatial"] != old[r["folder"], r["seed"]] for r in rows):
        raise ValueError("Spatial replay differs")
    report = {
        cat: {
            key: mean(r["scores"][key] for r in rows if cat == "all" or r["category"] == cat)
            for key in rows[0]["scores"]
        }
        for cat in ("all", "sword", "axe")
    }
    print(report, flush=True)
    save_json(OUTPUT / "diagnosis.json", dict(summary=report, rows=rows, sha256=digest(path)))


if __name__ == "__main__":
    run()
