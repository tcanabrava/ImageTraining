"""Post-hoc grip/axis exchanges on frozen predictions, with no refitting."""

from hashlib import sha256
from multiprocessing import get_context
from statistics import mean

import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_palm import score
from palm_features import CONFIG, OUTPUT, cohort
import train_joint_grip as joint

SOURCES = ("peak", "shared", "polar")


def exchange(split, report, selected):
    path = OUTPUT / f"{split}-predictions.json"
    if sha256(path.read_bytes()).hexdigest() != report["prediction_sha256"]:
        raise ValueError("Predictions changed")
    predicted = joint.read(path)["records"]
    peak = joint.read(joint.OUTPUT / f"{split}-predictions.json")
    root, size, scale, pairs = cohort(split)
    tasks = []
    for row, ref in pairs:
        key = row["folder"]
        options = {}
        for seed, records in predicted.items():
            src = dict(peak=peak[seed][key]["native_options"][1])
            for mode in SOURCES[1:]:
                name = f"{mode}-{selected[seed][mode]}" if split == "validation" else mode
                src[mode] = records[key][name]
            options[int(seed)] = {f"{g}/{a}": src[g][:2] + src[a][2:] for g in SOURCES for a in SOURCES}
        tasks.append(("probe", root, size, scale, row, ref, options))
    with get_context("spawn").Pool(5, initializer=banks.initialize) as pool:
        rows = [r for batch in pool.imap(score, tasks) for r in batch]
    save_json(OUTPUT / f"{split}-exchange.json", rows)

    def summary(group):
        out = {}
        for g in SOURCES:
            for a in SOURCES:
                name = f"{g}/{a}"
                scores = [r[name]["visible"] for r in group]
                out[name] = dict(visible=mean(scores), zero=scores.count(0))
        return out

    overall = summary(rows)
    for name in SOURCES:
        if abs(overall[f"{name}/{name}"]["visible"] - report["palms"][name]["visible"]) > 1e-10:
            raise ValueError("Diagonal changed")
    print(split, overall, flush=True)
    result = dict(palms=overall)
    if split == "test":
        for key in ("seed", "view", "category", "pose"):
            result[key] = {
                str(value): summary([r for r in rows if r[key] == value])
                for value in sorted({r[key] for r in rows})
            }
        result["without_pose"] = {
            pose: summary([r for r in rows if r["pose"] != pose])
            for pose in sorted({r["pose"] for r in rows})
        }
    return result


if __name__ == "__main__":
    cfg = joint.read(CONFIG)
    report = joint.read(OUTPUT / "comparison.json")
    for seed in cfg["seeds"]:
        states = [
            torch.load(
                OUTPUT / f"{seed}-{mode}-{cfg['mask_start']}.pt", weights_only=True, map_location="cpu"
            )["model"]
            for mode in ("mask", "polar")
        ]
        if not all(torch.equal(states[0][k], states[1][k]) for k in states[0]):
            raise ValueError("Inconsistent warm start")
    save_json(
        OUTPUT / "exchange.json",
        {
            split: exchange(split, report[split], report["selection"]["selected"])
            for split in ("validation", "test")
        },
    )
