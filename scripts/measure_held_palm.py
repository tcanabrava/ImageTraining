"""Score matched encoder-body splits, grip damping and fold averages on locked clips."""

import argparse
from statistics import mean

import numpy as np
import torch

import center_features as centers
from equipment_fitter.data import save_json
from measure_joint_grip import pose
from measure_palm_anatomy import digest, fresh, load, render, summary
from measure_wrist import angle_error, twist_samples
from train_held_palm import CONFIG, MODES, OUTPUT, encoder, extract
import train_joint_grip as joint
from train_palm import Palm
import wrist_features as wrist


def damp(p, center, factor):
    # Pose is [grip x, grip y, axis x, axis y] in pixels.
    return [c + factor * (x - c) for x, c in zip(p[:2], center, strict=True)] + p[2:]


def average(a, b):
    return {
        key: {m: [(x + y) / 2 for x, y in zip(p, b[key][m], strict=True)] for m, p in row.items()}
        for key, row in a.items()
    }


@torch.no_grad()
def freeze(dataset, cfg, destination):
    records, hashes, peaks, training = {}, {}, {}, {}
    for seed in cfg["seeds"]:
        for fold in (0, 1, None):
            full = fold is None
            cell = f"full-{seed}" if full else f"{fold}-{seed}"
            path = None if full else encoder(fold, seed)[0]
            pack = extract(dataset, seed, path)
            model = Palm(pack["features"].shape[-1]).eval()
            peak = pack["centers"][pack["index"], 0] * dataset[1]
            peaks[cell] = dict(zip(pack["folders"], peak.tolist(), strict=True))
            records[cell] = {key: {} for key in pack["folders"]}
            for mode in ("full",) if full else MODES:
                checkpoint = wrist.OUTPUT / f"{seed}-paired-80.pt" if full else OUTPUT / f"{cell}-{mode}.pt"
                state = load(checkpoint, pack, seed, hashes)
                if state["config"] != joint.read(wrist.CONFIG):
                    raise ValueError("Unexpected training protocol")
                if full:
                    if state["mode"] != "paired" or state["side"] != 80:
                        raise ValueError("Unexpected wrist control")
                else:
                    if (state["mode"], state["fold"]) != (mode, fold):
                        raise ValueError("Wrong fold checkpoint")
                    training[checkpoint.name] = state["stats"]
                model.load_state_dict(state["model"])
                pred = model(pack, slice(None), False) * dataset[1]
                for key, points in zip(pack["folders"], pred.numpy(), strict=True):
                    row = records[cell][key]
                    row[mode] = pose(points)
                    row[mode + "_half"] = damp(row[mode], peaks[cell][key], cfg["shrink"])
            if not full:
                # Swap only the grip to separate its IoU contribution from the projected axis.
                for row in records[cell].values():
                    row["held_grip"] = row["held"][:2] + row["seen"][2:]
                    row["held_axis"] = row["seen"][:2] + row["held"][2:]
        records[f"avg-{seed}"] = average(records[f"0-{seed}"], records[f"1-{seed}"])
    records["full-avg"] = average(*(records[f"full-{s}"] for s in cfg["seeds"]))
    path = destination / "predictions.json"
    save_json(path, dict(config=cfg, records=records, peaks=peaks, hashes=hashes, training=training))
    return records, peaks, training, digest(path)


def group(rows):
    methods = (
        ["full", "full_half"]
        if "full" in rows[0]
        else [*MODES, *(m + "_half" for m in MODES), "held_grip", "held_axis"]
    )
    result = summary(rows, methods)
    result["observations"] = len(rows)
    if "center_px" in rows[0]:
        result["center_px"] = mean(r["center_px"] for r in rows)
    if "held" in methods:
        total = result["held"]["visible"] - result["seen"]["visible"]
        grip = (total + result["held_grip"]["visible"] - result["held_axis"]["visible"]) / 2
        result.update(gain=total, grip_gain=grip, axis_gain=total - grip)
    return result


def evaluate(replay):
    cfg = joint.read(CONFIG)
    dataset = fresh(joint.read(centers.CONFIG), centers.OUTPUT) if replay else fresh(cfg, OUTPUT)
    destination = OUTPUT / "replay" if replay else OUTPUT
    destination.mkdir(parents=True, exist_ok=True)
    records, peaks, training, sha = freeze(dataset, cfg, destination)
    print("Predictions frozen", sha, flush=True)
    rows = render(dataset, records, "probe" if replay else "fresh", destination)
    meta = {r["folder"]: r for r, _ in dataset[-1]}
    if replay:
        previous = {
            (r["seed"], r["folder"]): r["plain"]["visible"]
            for r in joint.read(centers.OUTPUT / "frames.json")
        }
    low, high = (radius * dataset[1] for radius in joint.read(centers.CONFIG)["radii"])
    for row in rows:
        cell, key = row["seed"], row["folder"]
        info = meta[key]
        row.update(body=info["body"], motion=info["clip"])
        if cell in peaks:
            delta = np.array(peaks[cell][key]) - info["parts"][0]["origin"][:2]
            error = float(np.linalg.norm(delta))
            row.update(
                center_px=error,
                initial_error="small" if error < low else "medium" if error < high else "large",
            )
            if replay and "full" in row:
                old_key = "-".join([cell.split("-")[1]] * 3)
                if abs(previous[old_key, key] - row["full"]["visible"]) > 1e-10:
                    raise ValueError("Wrist baseline changed")
    save_json(destination / "frames.json", rows)
    matched = [r for r in rows if "held" in r and "center_px" in r]
    report = dict(
        config=cfg,
        cohort="centers-replay" if replay else "new",
        prediction_sha256=sha,
        training=training,
        overall=group(matched),
        fold_average=group([r for r in rows if r["seed"].startswith("avg-")]),
        full=group([r for r in rows if "full" in r and "center_px" in r]),
        full_average=group([r for r in rows if r["seed"] == "full-avg"]),
    )
    motions = joint.read(centers.CONFIG)["motions"] if replay else cfg["motions"]
    turns = twist_samples(dataset, records, motions)
    save_json(destination / "turns.json", turns)
    report["turn_mae"] = {}
    for method in (*MODES, "full"):
        for averaged in (False, True):
            errors = [
                angle_error(t["estimates"][method], t["truth"])
                for t in turns
                if method in t["estimates"] and (t["seed"] not in peaks) == averaged
            ]
            report["turn_mae"][method + ("_avg" if averaged else "")] = mean(errors)
    report["ensemble_by_motion"] = {}
    for motion in sorted({r["motion"] for r in rows}):
        section = [r for r in rows if r["motion"] == motion]
        report["ensemble_by_motion"][motion] = {
            method
            + ("_avg" if averaged else ""): mean(
                r[method]["visible"] for r in section if method in r and ("center_px" not in r) == averaged
            )
            for method in (*MODES, "full")
            for averaged in (False, True)
        }
    for key in ("seed", "view", "body", "motion", "category", "initial_error"):
        report[key] = {
            k: group([r for r in matched if r[key] == k]) for k in sorted({r[key] for r in matched})
        }
    save_json(destination / "comparison.json", report)
    print(report["overall"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    evaluate(args.replay)
