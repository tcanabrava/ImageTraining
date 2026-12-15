"""Evaluate shared anatomy supervision and the fixed hybrid on unseen motion clips."""

from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_joint_grip import pose
from measure_palm import score
import palm_features as palm
import train_joint_grip as joint
from train_palm import Palm, read_pack
from train_palm_anatomy import Anatomy, CONFIG, OUTPUT

METHODS = ("peak", "hybrid", "shared", "anatomy")


def fresh(cfg, output=OUTPUT):
    root = output / "fresh"
    manifest = joint.read(root / "frames.json")
    if manifest["config"] != cfg:
        raise ValueError("Unexpected motion protocol")
    rows = manifest["frames"]
    refs = joint.reference_banks(rows)
    pairs = [(r, joint.neutral_reference(refs[joint.match_key(r)])) for r in rows if not r["reference"]]
    keys = {(r["body"], r["view"], r["pose"], r["name"]) for r, _ in pairs}
    expected = {
        (f"fresh-{i}", v, f"{m}-{t}", n)
        for i in range(len(cfg["profiles"]))
        for v in cfg["views"]
        for m in cfg["motions"]
        for t in range(cfg["phases"])
        for n in cfg["designs"]
    }
    if keys != expected or len(pairs) != len(keys):
        raise ValueError("Unexpected motion cohort")
    return root, manifest["size"], manifest["ortho_scale"], pairs


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path, pack, seed, hashes):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["seed"] != seed or state["parent_sha256"] != pack["parent_sha256"]:
        raise ValueError("Unexpected encoder")
    hashes[str(path)] = digest(path)
    return state


@torch.no_grad()
def anatomical(pack, seed, step, cfg, hashes):
    state = load(OUTPUT / f"{seed}-anatomy-{step}.pt", pack, seed, hashes)
    if state["config"] != cfg or state["palm_config"] != pack["config"] or state["step"] != step:
        raise ValueError("Unexpected anatomical checkpoint")
    model = Anatomy(pack["features"].shape[-1], len(cfg["landmarks"]))
    model.load_state_dict(state["model"])
    return model.eval()(pack, slice(None))


def render(dataset, records, split, output=OUTPUT):
    root, size, scale, pairs = dataset
    tasks = [
        (split, root, size, scale, r, ref, {seed: poses[r["folder"]] for seed, poses in records.items()})
        for r, ref in pairs
    ]
    worker = partial(score, export=output / "review" if split == "fresh" else None)
    with get_context("spawn").Pool(5, initializer=banks.initialize) as pool:
        return [r for batch in pool.imap(worker, tasks) for r in batch]


def calibrate(cfg):
    dataset = palm.cohort("validation")
    folders = [r["folder"] for r, _ in dataset[-1]]
    records = {}
    hashes = {}
    for seed in cfg["seeds"]:
        data = read_pack("validation", seed, True, folders, joint.read(palm.CONFIG))
        records[seed] = {key: {} for key in folders}
        for step in cfg["checkpoints"]:
            pred, _ = anatomical(data, seed, step, cfg, hashes)
            for key, points in zip(folders, (pred * dataset[1]).numpy(), strict=True):
                records[seed][key][step] = pose(points)
    save_json(OUTPUT / "validation-predictions.json", records)
    rows = render(dataset, records, "validation")
    trials = {
        seed: {
            step: mean(r[step]["visible"] for r in rows if r["seed"] == seed) for step in cfg["checkpoints"]
        }
        for seed in cfg["seeds"]
    }
    shared = joint.read(palm.OUTPUT / "selection.json")
    choice = {
        seed: dict(anatomy=max(scores, key=scores.get), shared=shared["selected"][str(seed)]["shared"])
        for seed, scores in trials.items()
    }
    policy = dict(config=cfg, trials=trials, selected=choice, hashes=hashes)
    save_json(OUTPUT / "selection.json", policy)
    print(trials, choice, flush=True)
    return policy


@torch.no_grad()
def strongest_peak(dataset, seed, pack, hashes):
    parent, _ = joint.load_parent(seed)
    state = load(joint.OUTPUT / f"seed-{seed}" / "native.pt", pack, seed, hashes)
    if state["mode"] != "native" or state["settings"] != joint.read(joint.CONFIG):
        raise ValueError("Wrong peak checkpoint")
    # Use the per-item parent and full original joint network for the old strongest peak.
    peak = joint.JointGrip(state["width"])
    peak.load_state_dict(state["model"])
    features = joint.extract(parent, dataset, state["settings"])
    return joint.infer(peak, features, "native")[1][:, 1]


@torch.no_grad()
def freeze(dataset, cfg, policy):
    records = {}
    hashes = {}
    landmarks = {}
    for seed, choice in policy["selected"].items():
        pack = palm.extract(dataset, seed, True)
        model = Palm(pack["features"].shape[-1])
        state = load(palm.OUTPUT / f"{seed}-shared-{choice['shared']}.pt", pack, seed, hashes)
        if (
            state["config"] != pack["config"]
            or state["mode"] != "shared"
            or state["step"] != choice["shared"]
        ):
            raise ValueError("Wrong shared checkpoint")
        model.load_state_dict(state["model"])
        shared = model.eval()(pack, slice(None), False)
        aux, marks = anatomical(pack, seed, choice["anatomy"], cfg, hashes)
        if (
            hashes[str(OUTPUT / f"{seed}-anatomy-{choice['anatomy']}.pt")]
            != policy["hashes"][str(OUTPUT / f"{seed}-anatomy-{choice['anatomy']}.pt")]
        ):
            raise ValueError("Anatomical checkpoint changed after validation")
        pred = strongest_peak(dataset, seed, pack, hashes)
        records[seed] = {}
        landmarks[seed] = {}
        for i, key in enumerate(pack["folders"]):
            p, s, a = [pose((x[i] * dataset[1]).numpy()) for x in (pred, shared, aux)]
            records[seed][key] = dict(peak=p, shared=s, hybrid=p[:2] + s[2:], anatomy=a)
            landmarks[seed][key] = (marks[i] * dataset[1]).tolist()
    path = OUTPUT / "fresh-predictions.json"
    save_json(path, dict(records=records, landmarks=landmarks, hashes=hashes, policy=policy))
    return records, landmarks, digest(path)


def summary(rows, methods=METHODS):
    result = {}
    for name in methods:
        result[name] = {k: mean(r[name][k] for r in rows) for k in rows[0][name]}
        result[name]["zero"] = sum(r[name]["visible"] == 0 for r in rows)
    return result


def evaluate(cfg, policy):
    dataset = fresh(cfg)
    records, marks, fingerprint = freeze(dataset, cfg, policy)
    rows = render(dataset, records, "fresh")
    frames = {r["folder"]: r for r, _ in dataset[-1]}
    for r in rows:
        meta = frames[r["folder"]]
        r.update(body=meta["body"], motion=meta["clip"])
        r["joint_errors"] = np.linalg.norm(
            np.array(marks[r["seed"]][r["folder"]]) - meta["landmarks"], axis=1
        ).tolist()
    save_json(OUTPUT / "fresh-frames.json", rows)
    report = dict(
        policy=policy,
        predictions_sha256=fingerprint,
        observations=len(rows),
        overall=summary(rows),
        landmarks_px=dict(
            zip(cfg["landmarks"], np.mean([r["joint_errors"] for r in rows], axis=0).tolist(), strict=True)
        ),
    )
    for key in ("seed", "view", "body", "motion", "category"):
        report[key] = {
            str(k): summary([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})
        }
    save_json(OUTPUT / "comparison.json", report)
    print(report["overall"])


if __name__ == "__main__":
    torch.set_num_threads(3)
    cfg = joint.read(CONFIG)
    evaluate(cfg, calibrate(cfg))
