"""Replay the frozen policy on the former 384 px validation and 576 px regression frames."""

from multiprocessing import get_context

import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_palm_anatomy import summary
from measure_palm_projection import MODES, freeze, score
import palm_features as palm
from palm_projection import OUTPUT
import train_joint_grip as joint


def replay(split, policy):
    dataset = palm.cohort(split)
    root, size, scale, pairs = dataset
    dest = OUTPUT / "replay" / split
    records, _, sha = freeze(dataset, dest, MODES, policy)
    methods = list(
        dict.fromkeys(["baseline", policy["coordinates"], policy["selected"], policy["automatic"]])
    )
    tasks = []
    for row, ref in pairs:
        options = {s: {m: poses[row["folder"]][m] for m in methods} for s, poses in records.items()}
        tasks.append((root, size, scale, dict(row, clip=row.get("clip", row["pose"])), ref, options, None))
    with get_context("spawn").Pool(4, initializer=banks.initialize) as pool:
        rows = [r for group in pool.imap(score, tasks) for r in group]
    styles = {row["folder"]: row.get("style", "studio") for row, _ in pairs}
    save_json(dest / "frames.json", rows)
    result = dict(
        prediction_sha256=sha,
        observations=len(rows),
        overall=summary(rows, methods),
        style={
            s: summary([r for r in rows if styles[r["folder"]] == s], methods)
            for s in sorted(set(styles.values()))
        },
    )
    print(split, {k: round(v["visible"], 4) for k, v in result["overall"].items()}, flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    policy = joint.read(OUTPUT / "selection.json")
    save_json(OUTPUT / "replay/comparison.json", {s: replay(s, policy) for s in ("validation", "test")})
