"""Measure natural placements and responses to a controlled center displacement."""

import argparse
from itertools import product
from statistics import mean

import numpy as np
import torch

from center_features import CONFIG, OUTPUT, distinct, stress_offsets
from equipment_fitter.data import save_json
from measure_joint_grip import pose
from measure_palm_anatomy import digest, fresh, load, render, strongest_peak, summary
import palm_features as palm
from train_centers import checkpoint
import train_joint_grip as joint
from train_palm import Palm
import wrist_features as wrist

METHODS = ("plain", "shift")


def variant(pack, j):
    return dict(pack, **{k: pack[k][:, j : j + 1] for k in ("native", "features", "centers")})


@torch.no_grad()
def freeze(dataset, cfg, destination):
    size = dataset[1]
    records = {}
    hashes = {}
    probes = {}
    seeds = cfg["seeds"]
    offsets = stress_offsets(distinct(dataset), cfg["stress_radius"])
    for encoder in seeds:
        pack = palm.extract(dataset, encoder, True, offsets, 80)
        clean = wrist.recrop(dataset, variant(pack, 0), 80)
        torch.testing.assert_close(pack["native"][:, 0:1], clean, rtol=0, atol=0)
        peak = strongest_peak(dataset, encoder, pack, hashes)
        model = Palm(pack["features"].shape[-1]).eval()
        for init, order in product(seeds, repeat=2):
            cell = f"{encoder}-{init}-{order}"
            base = pack["centers"][pack["index"], 0] * size
            records[cell] = {key: {} for key in pack["folders"]}
            probes[cell] = {
                key: dict(center=center.tolist()) for key, center in zip(pack["folders"], base, strict=True)
            }
            if encoder == init == order:
                for key, points in zip(pack["folders"], peak * size, strict=True):
                    records[cell][key]["peak"] = pose(points.numpy())
            for method in METHODS:
                shift = method == "shift"
                state = load(checkpoint(encoder, init, order, shift), pack, encoder, hashes)
                if (state["config"], state["wrist"], state["init"], state["order"], state["shift"]) != (
                    cfg,
                    joint.read(wrist.CONFIG),
                    init,
                    order,
                    shift,
                ):
                    raise ValueError("Unexpected checkpoint")
                model.load_state_dict(state["model"])
                outputs = [
                    model(variant(pack, j), slice(None), False) * size for j in range(offsets.shape[1])
                ]
                for i, key in enumerate(pack["folders"]):
                    records[cell][key][method] = pose(outputs[0][i].numpy())
                    probes[cell][key][method] = [pred[i, 0].tolist() for pred in outputs[1:]]
    path = destination / "predictions.json"
    save_json(path, dict(records=records, probes=probes, hashes=hashes, config=cfg))
    return records, probes, digest(path)


def stability(truth, position, perturbed):
    return dict(
        stress_grip_px=float(np.linalg.norm(perturbed - truth, axis=1).mean()),
        response_px=float(np.linalg.norm(perturbed - position, axis=1).mean()),
    )


def group(rows):
    result = summary(rows, METHODS)
    result["observations"] = len(rows)
    result["center_px"] = mean(r["center_px"] for r in rows)
    result["gain"] = result["shift"]["visible"] - result["plain"]["visible"]
    return result


def evaluate(replay):
    cfg = joint.read(CONFIG)
    dataset = fresh(joint.read(wrist.CONFIG), wrist.OUTPUT) if replay else fresh(cfg, OUTPUT)
    destination = OUTPUT / "replay" if replay else OUTPUT
    records, probes, sha = freeze(dataset, cfg, destination)
    print("Predictions frozen", sha, flush=True)
    rows = render(dataset, records, "probe" if replay else "fresh", destination)
    meta = {r["folder"]: r for r, _ in dataset[-1]}
    if replay:
        previous = {(str(r["seed"]), r["folder"]): r for r in joint.read(wrist.OUTPUT / "frames.json")}
    controls = []
    for r in rows:
        cell, key = r["seed"], r["folder"]
        encoder, init, order = cell.split("-")
        info = meta[key]
        truth = np.array(info["parts"][0]["origin"][:2])
        probe = probes[cell][key]
        r.update(
            encoder=encoder,
            init=init,
            order=order,
            motion=info["clip"],
            body=info["body"],
            center_px=float(np.linalg.norm(probe["center"] - truth)),
        )
        low, high = (radius * dataset[1] for radius in cfg["radii"])
        r["initial_error"] = (
            "small" if r["center_px"] < low else "medium" if r["center_px"] < high else "large"
        )
        for m in METHODS:
            position = np.array(records[cell][key][m][:2])
            r[m].update(stability(truth, position, np.array(probe[m])))
        if "peak" in r:
            controls.append(r)
            if replay:
                for method, old in [("plain", "paired-80"), ("peak", "peak")]:
                    if abs(r[method]["visible"] - previous[encoder, key][old]["visible"]) > 1e-10:
                        raise ValueError("Earlier results changed")
    save_json(destination / "frames.json", rows)
    report = dict(
        config=cfg,
        cohort="wrist-replay" if replay else "new",
        prediction_sha256=sha,
        overall=group(rows),
        diagonal=group(controls),
        peak=summary(controls, ["peak"])["peak"],
    )
    for key in ("seed", "encoder", "init", "order", "view", "body", "motion", "category", "initial_error"):
        report[key] = {k: group([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}
    save_json(destination / "comparison.json", report)
    print(report["overall"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    evaluate(args.replay)
