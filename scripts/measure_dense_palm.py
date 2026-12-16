"""Choose on development clips and test one frozen rule on untouched camera/body combinations."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from equipment_fitter.data import save_json
from measure_palm_anatomy import digest, fresh, load
import measure_palm_loss as evaluation
from palm_sampling import extract
import train_dense_palm as dense
import train_joint_grip as joint
from train_palm import Palm
import train_palm_loss as loss
import wrist_features as wrist

ORIGINAL = ("studio", "pooled_original", "spatial_original")
EXPANDED = ("pooled_expanded", "spatial_expanded")
METHODS = (*ORIGINAL, *EXPANDED)


def trained(name, pack, seed, hashes):
    cfg = joint.read(dense.CONFIG)
    if name == "baseline":
        path = loss.checkpoint(seed, name)
        state = load(path, pack, seed, hashes)
        if state["mode"] != name or state["config"] != joint.read(loss.CONFIG):
            raise ValueError("Unexpected control")
        model = Palm(pack["features"].shape[-1])
    else:
        head, source = ("pooled", "studio") if name == "studio" else name.split("_")
        path = dense.checkpoint(seed, head, source)
        state = load(path, pack, seed, hashes)
        if (state["config"], state["head"], state["source"]) != (cfg, head, source):
            raise ValueError("Unexpected dense checkpoint")
        model = dense.factory(head, cfg)(pack["features"].shape[-1])
    if state["wrist"] != joint.read(wrist.CONFIG):
        raise ValueError("Changed wrist protocol")
    model.load_state_dict(state["model"])
    return model.eval()


@torch.no_grad()
def freeze(dataset, dest, methods, policy=None):
    cfg = joint.read(dense.CONFIG)
    hashes = {}
    estimates = {}
    for seed in cfg["seeds"]:
        pack = extract(dataset, seed)
        estimates[seed] = {
            name: trained(name, pack, seed, hashes)(pack, slice(None), False) for name in methods
        }
    records = evaluation.poses(dataset, estimates)
    if policy:
        if policy["selected"] not in methods:
            # One of the earlier loss or sampling conditions won on development.
            previous, _ = evaluation.freeze(dataset, joint.read(loss.CONFIG), dest / "sampling")
            saved = joint.read(dest / "sampling/predictions.json")
            hashes.update(saved["hashes"])
            for seed, frames in records.items():
                for key, row in frames.items():
                    if previous[seed][key]["baseline"] != row["baseline"]:
                        raise ValueError("Baseline changed")
                    row[policy["selected"]] = previous[seed][key][policy["selected"]]
        for path, sha in hashes.items():
            if policy["hashes"][path] != sha:
                raise ValueError("Weights changed after selection")
    path = dest / "predictions.json"
    save_json(path, dict(records=records, hashes=hashes, config=cfg, policy=policy))
    return records, digest(path)


def develop(stage):
    methods = ORIGINAL if stage == "original" else EXPANDED
    cfg = joint.read(loss.CONFIG)
    dataset = fresh(cfg, loss.OUTPUT)
    dest = dense.OUTPUT / stage
    records, sha = freeze(dataset, dest, ("baseline", *methods))
    _, report = evaluation.score(dataset, records, cfg["motions"], dest, sha)
    save_json(dest / "comparison.json", report)
    print(stage, {k: round(v["visible"] * 100, 2) for k, v in report["overall"].items()}, flush=True)


def select():
    cfg = joint.read(dense.CONFIG)
    scores = {}
    hashes = {}
    inputs = {}
    for root in (loss.OUTPUT / "development", dense.OUTPUT / "original", dense.OUTPUT / "expanded"):
        report = joint.read(root / "comparison.json")
        sha = digest(root / "predictions.json")
        if sha != report["prediction_sha256"]:
            raise ValueError("Predictions changed since scoring")
        inputs[str(root)] = sha
        frozen = joint.read(root / "predictions.json")
        if frozen["config"] != joint.read(loss.CONFIG if root.parent == loss.OUTPUT else dense.CONFIG):
            raise ValueError("Different protocols")
        for path, h in frozen["hashes"].items():
            if hashes.setdefault(path, h) != h or h != digest(Path(path)):
                raise ValueError("Different checkpoint")
        for name, metrics in report["overall"].items():
            if scores.setdefault(name, metrics["visible"]) != metrics["visible"]:
                raise ValueError("Development baseline changed")
    if set(scores) != set(
        (
            *METHODS,
            *joint.read(loss.CONFIG)["transverse"],
            "resize",
            "zoom",
            "matched",
            "shifts",
            "registered",
        )
    ):
        raise ValueError("Missing development candidate")
    policy = dict(
        selected=max(scores, key=scores.get), scores=scores, hashes=hashes, inputs=inputs, config=cfg
    )
    path = dense.OUTPUT / "selection.json"
    if path.exists() and joint.read(path) != policy:
        raise ValueError("A different selection is already frozen")
    save_json(path, policy)
    print("Selected", policy["selected"], scores, flush=True)


def replays():
    # Earlier clips were already inspected. They never enter model selection.
    results = {}
    for name in ("held", "centers", "wrist"):
        source = evaluation.COHORTS[name]
        cfg = joint.read(source.CONFIG)
        dataset = fresh(cfg, source.OUTPUT)
        dest = dense.OUTPUT / "replay" / name
        records, sha = freeze(
            dataset,
            dest,
            ("baseline", "pooled_original", "spatial_original", "pooled_expanded", "spatial_expanded"),
        )
        rows, report = evaluation.score(dataset, records, cfg["motions"], dest, sha)
        evaluation.check_replay(rows, name)
        save_json(dest / "comparison.json", report)
        results[name] = {
            k: report[k] for k in ("prediction_sha256", "observations", "overall", "turn_mae", "seed")
        }
        print(name, {k: round(v["visible"] * 100, 2) for k, v in report["overall"].items()}, flush=True)
    save_json(dense.OUTPUT / "replay/comparison.json", results)


def paired(rows, method):
    def gain(row):
        return row[method]["visible"] - row["baseline"]["visible"]

    result = dict(gain=mean(map(gain, rows)))
    for key in ("seed", "view", "body", "motion", "category"):
        groups = sorted({r[key] for r in rows})
        result[key] = {str(k): mean(gain(r) for r in rows if r[key] == k) for k in groups}
        if len(groups) > 1:
            result["without_" + key] = {str(k): mean(gain(r) for r in rows if r[key] != k) for k in groups}
    return result


def confirm():
    policy = joint.read(dense.OUTPUT / "selection.json")
    cfg = joint.read(dense.CONFIG)
    if cfg != policy["config"]:
        raise ValueError("Confirmation protocol changed")
    dataset = fresh(cfg, dense.OUTPUT)
    dest = dense.OUTPUT / "confirmation"
    records, sha = freeze(dataset, dest, ("baseline", *METHODS), policy)
    rows, report = evaluation.score(dataset, records, cfg["motions"], dest, sha, True)
    report.update(policy=policy, paired=paired(rows, policy["selected"]))
    save_json(dest / "comparison.json", report)
    print("Confirmation", {k: round(v["visible"] * 100, 2) for k, v in report["overall"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("original", "expanded", "select", "confirm", "replay"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.stage == "select":
        select()
    elif args.stage == "replay":
        replays()
    elif args.stage == "confirm":
        confirm()
    else:
        develop(args.stage)
