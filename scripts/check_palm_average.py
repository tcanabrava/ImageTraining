"""Replay averaging across full-data seeds, varying grip and projected axis separately."""

from statistics import mean

import torch

import center_features as centers
from equipment_fitter.data import save_json
from measure_held_palm import average
from measure_palm_anatomy import digest, fresh, render, summary
import train_held_palm as held
import train_joint_grip as joint
import train_palm_anatomy as anatomy
import wrist_features as wrist


def compare(source, root, method):
    dataset = fresh(joint.read(source.CONFIG), source.OUTPUT)
    path = root / "predictions.json"
    previous = joint.read(root / "comparison.json")
    if previous["prediction_sha256"] != digest(path):
        raise ValueError("Changed predictions")
    pack = joint.read(path)
    seeds = joint.read(wrist.CONFIG)["seeds"]
    for seed in seeds:
        checkpoint = wrist.OUTPUT / f"{seed}-paired-80.pt"
        if digest(checkpoint) != pack["hashes"][str(checkpoint)]:
            raise ValueError("Changed wrist checkpoint")
    a, b = [f"full-{s}" if method == "full" else str(s) for s in seeds]
    left, right = [pack["records"][s] for s in (a, b)]
    avg = average(left, right)
    records = {}
    # ga and gb keep the respective axis with a mean grip. da and db keep the grip with a mean axis.
    for key, entry in avg.items():
        p, q, r = left[key][method], right[key][method], entry[method]
        records[key] = dict(
            a=p, b=q, both=r, ga=r[:2] + p[2:], gb=r[:2] + q[2:], da=p[:2] + r[2:], db=q[:2] + r[2:]
        )
    rows = render(dataset, {"probe": records}, "probe")
    base = {(str(r["seed"]), r["folder"]): r for r in joint.read(root / "frames.json")}
    for row in rows:
        key = row["folder"]
        row["motion"] = base[a, key]["motion"]
        for name, cell in (("a", a), ("b", b), ("both", "full-avg")):
            if cell == "full-avg" and method != "full":
                continue
            if row[name]["visible"] != base[cell, key][method]["visible"]:
                raise ValueError("Original score changed")

    def group(part):
        def iou(*names):
            return mean(r[m]["visible"] for r in part for m in names)

        return dict(
            frames=len(part),
            individual=iou("a", "b"),
            grip=iou("ga", "gb"),
            axis=iou("da", "db"),
            both=iou("both"),
            zero_individual=sum(r[m]["visible"] == 0 for r in part for m in ("a", "b")),
            zero_both=sum(r["both"]["visible"] == 0 for r in part),
        )

    report = dict(
        prediction_sha256=previous["prediction_sha256"],
        overall=group(rows),
        seeds=summary(rows, ["a", "b", "both", "ga", "gb", "da", "db"]),
        motion={k: group([r for r in rows if r["motion"] == k]) for k in sorted({r["motion"] for r in rows})},
    )
    print(source.OUTPUT, report["overall"], flush=True)
    return report


if __name__ == "__main__":
    torch.set_num_threads(3)
    save_json(
        held.OUTPUT / "average.json",
        dict(
            new=compare(held, held.OUTPUT, "full"),
            centers=compare(centers, held.OUTPUT / "replay", "full"),
            wrist=compare(wrist, wrist.OUTPUT, "paired-80"),
            anatomy=compare(anatomy, wrist.OUTPUT / "replay", "paired-80"),
        ),
    )
