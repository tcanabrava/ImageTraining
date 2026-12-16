"""Measure registered inputs and geometric and silhouette losses on shared palm frames."""

import argparse
from collections import defaultdict
from statistics import mean

import torch

import center_features as centers
from equipment_fitter.data import save_json
from measure_joint_grip import pose
from measure_palm_anatomy import digest, fresh, load, render, summary
from measure_wrist import angle_error, twist_samples
from palm_sampling import extract, samplings
import train_held_palm as held
import train_joint_grip as joint
from train_palm import Palm
import train_palm_loss as loss
import wrist_features as wrist

COHORTS = dict(development=loss, held=held, centers=centers, wrist=wrist)


def check_replay(rows, name):
    if name == "development":
        return
    root = held.OUTPUT / "replay" if name == "centers" else COHORTS[name].OUTPUT
    previous = {(str(r["seed"]), r["folder"]): r for r in joint.read(root / "frames.json")}
    for r in rows:
        seed, method = (str(r["seed"]), "paired-80") if name == "wrist" else (f"full-{r['seed']}", "full")
        if r["baseline"]["visible"] != previous[seed, r["folder"]][method]["visible"]:
            raise ValueError(f"{name} wrist control changed")


def poses(dataset, predictions):
    size = dataset[1]
    result = {}
    for seed, methods in predictions.items():
        result[seed] = {r["folder"]: {} for r, _ in dataset[-1]}
        for name, points in methods.items():
            if not torch.isfinite(points).all():
                raise ValueError("Nonfinite prediction")
            for key, point in zip(result[seed], (points * size).numpy(), strict=True):
                result[seed][key][name] = pose(point)
    return result


@torch.no_grad()
def freeze(dataset, cfg, dest):
    hashes = {}
    estimates = {}
    baseline = {}
    variants = {}
    for seed in cfg["seeds"]:
        pack = extract(dataset, seed)
        estimates[seed] = {}
        variants[seed] = defaultdict(list)
        for name in cfg["transverse"]:
            state = load(loss.checkpoint(seed, name), pack, seed, hashes)
            if (state["mode"], state["config"], state["wrist"]) != (name, cfg, joint.read(wrist.CONFIG)):
                raise ValueError("Loss checkpoint changed")
            model = Palm(pack["features"].shape[-1]).eval()
            model.load_state_dict(state["model"])
            estimates[seed][name] = model(pack, slice(None), False)
            if name == "baseline":
                baseline[seed] = (model, pack["parent_sha256"])

    for group, transform in samplings(dataset, cfg["phase_px"]):
        transformed, images = transform.inputs(dataset)
        for seed, (model, sha) in baseline.items():
            pack = extract(transformed, seed, images)
            if pack["parent_sha256"] != sha:
                raise ValueError("Parent changed")
            pred = transform.restore(model(pack, slice(None), False))
            variants[seed][group].append(pred)
        del images
        print(group, transform, flush=True)

    for seed, draws in variants.items():
        torch.testing.assert_close(draws["native"][0], estimates[seed]["baseline"], atol=0, rtol=0)
        estimates[seed].update(
            resize=draws["resize"][0],
            zoom=draws["zoom"][0],
            matched=draws["matched"][0],
            shifts=torch.stack(draws["native"]).mean(0),
            registered=torch.stack(draws["matched"]).mean(0),
        )
    records = poses(dataset, estimates)
    path = dest / "predictions.json"
    save_json(path, dict(records=records, hashes=hashes, config=cfg))
    return records, digest(path)


def score(dataset, records, motions, dest, sha, export=False):
    print("Predictions frozen", sha, flush=True)
    rows = render(dataset, records, "fresh" if export else "probe", dest)
    methods = list(next(iter(next(iter(records.values())).values())))
    meta = {r["folder"]: r for r, _ in dataset[-1]}
    for r in rows:
        info = meta[r["folder"]]
        r.update(body=info["body"], motion=info["clip"])
    save_json(dest / "frames.json", rows)
    turns = twist_samples(dataset, records, motions)
    report = dict(
        prediction_sha256=sha,
        observations=len(rows),
        overall=summary(rows, methods),
        turn_mae={m: mean(angle_error(t["estimates"][m], t["truth"]) for t in turns) for m in methods},
    )
    for key in ("seed", "view", "body", "motion", "category"):
        report[key] = {
            str(k): summary([r for r in rows if r[key] == k], methods) for k in sorted({r[key] for r in rows})
        }
    return rows, report


def evaluate(name):
    source = COHORTS[name]
    cohort = joint.read(source.CONFIG)
    dataset = fresh(cohort, source.OUTPUT)
    dest = loss.OUTPUT / name
    cfg = joint.read(loss.CONFIG)
    records, sha = freeze(dataset, cfg, dest)
    rows, report = score(dataset, records, cohort["motions"], dest, sha, name == "development")
    check_replay(rows, name)
    report.update(config=cfg, cohort=name)
    save_json(dest / "comparison.json", report)
    print(name, {k: round(v["visible"] * 100, 2) for k, v in report["overall"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohorts", choices=COHORTS, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(3)
    for name in args.cohorts:
        evaluate(name)
