"""Cross-fit trust on the two earlier flat studies, lock selection, then score new clips."""

import argparse
from multiprocessing import get_context
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
import arm_data as arm
from arm_fit import proposals
import measure_orientation_banks as banks
from measure_palm_anatomy import fresh, digest, summary
from measure_temporal_palm import clip_inputs, scale_marks, score_layers
from palm_consensus import (
    CONFIG,
    OUTPUT,
    EXPERTS,
    RULES,
    LOSSES,
    evidence,
    predict,
    train,
    calibrate,
    review_scores,
    load_policy,
    ROUTING_CONFIG,
    ROUTING_OUTPUT,
    route_poses,
    continue_arc,
)
from report_temporal_palm import compare
import temporal_palm as prior
import train_joint_grip as joint

FOLDS = ("development", "confirmation")
BASELINE = "fallback_global"
METHODS = ("track", *RULES)


def assemble(output, config):
    dest = output / "fresh"
    cfg = joint.read(config)
    frames = []
    for i in range(len(cfg["profiles"])):
        shard = joint.read(dest / f"fresh-{i}.json")
        if shard["config"] != cfg or (shard["size"], shard["ortho_scale"]) != (576, 2.64):
            raise ValueError("Unexpected rendering protocol")
        if any(r["body"] != f"fresh-{i}" for r in shard["frames"]):
            raise ValueError("Mismatched shard")
        frames.extend(shard["frames"])
    save_json(dest / "frames.json", dict(config=cfg, size=576, ortho_scale=2.64, frames=frames))
    return fresh(cfg, output)


def previous(stage):
    study = prior if stage == "development" else arm
    dataset = fresh(joint.read(study.CONFIG), study.OUTPUT)
    root, size, _, pairs = dataset
    dest = arm.OUTPUT / stage
    path = dest / "predictions.json"
    frozen = joint.read(path)
    if digest(path) != joint.read(dest / "comparison.json")["prediction_sha256"]:
        raise ValueError("Stale predictions")
    saved = frozen["records"]
    scores = {r["folder"]: r for r in joint.read(dest / "frames.json")}
    truth = {r["folder"]: r["parts"][0] for r, _ in pairs}
    blocks = []
    targets = []
    labels = []
    for _, paths, grip, axis, slices, entries in clip_inputs(dataset, dest, "studio"):
        keys = [items[0][0] for items in entries]
        poses = {m: [saved[k]["poses"][m] for k in keys] for m in (*EXPERTS, BASELINE)}
        images = [joint.image(dest / "flat" / p.relative_to(root)) for p in paths]
        p, x = evidence(poses, images, axis, slices)
        blocks.append((p, x, entries, axis, grip, poses))
        targets.extend([[*truth[k]["origin"][:2], *truth[k]["axes"][0][:2]] for k in keys])
        for frame in entries:
            labels.append([mean(scores[k][m]["visible"] for k, _ in frame) for m in EXPERTS])
    features = torch.cat([b[1] for b in blocks])
    data = (features, np.concatenate([b[0] for b in blocks]) / size, np.asarray(targets) / size, labels)
    return dict(
        blocks=blocks,
        data=data,
        dataset=dataset,
        dest=dest,
        hashes=frozen["hashes"],
        ratio=frozen["ratio"],
        predictions=digest(path),
        scores=digest(dest / "frames.json"),
    )


def fit(studies):
    x, p, t, y = zip(*(s["data"] for s in studies))
    data = (torch.cat(x), np.concatenate(p), np.concatenate(t), np.concatenate(y))
    return {loss: train(*data, loss) for loss in LOSSES}


def expand(block, models, records, reviewer=None, *, arc=None, route=False):
    p, x, entries, axis, grip, poses = block
    estimates = predict(p, x, models)
    risk = review_scores(x, reviewer) if reviewer else None
    if arc is not None:
        estimates["arc"] = arc
        position = np.array(poses[BASELINE])
        position[:, :2] = arc[:, :2]
        estimates["arc_position"] = position
        if route:
            estimates["routed"] = route_poses(poses[BASELINE], arc, estimates["joint"])
            estimates = {k: estimates[k] for k in ("joint", "arc", "routed")}
    for i, frame in enumerate(entries):
        shared = {m: v[i].tolist() for m, v in estimates.items()}
        for k, part in frame:
            records[k] = dict(
                poses=scale_marks(
                    part,
                    axis,
                    grip,
                    dict(shared, track=poses["track"][i], fallback_global=poses[BASELINE][i]),
                )
            )
            if reviewer:
                records[k].update(review_score=float(risk[i]), review=bool(risk[i] >= reviewer["threshold"]))


def metrics(rows, methods=None):
    if methods is None:
        methods = (*METHODS, "arc", "arc_position") if "arc" in rows[0] else METHODS
        if "routed" in rows[0]:
            methods = ("track", BASELINE, "joint", "arc", "routed")
    results = summary(rows, methods)
    for m in methods:
        results[m]["below_10"] = sum(r[m]["visible"] < 0.1 for r in rows)
    return results


def score(dataset, source, dest, records, policy, *, methods=None):
    path = dest / "predictions.json"
    root, _, _, pairs = dataset
    if sorted(records) != sorted(r["folder"] for r, _ in pairs):
        raise ValueError("Incomplete predictions")
    save_json(path, dict(policy=policy, records=records))
    sha = digest(path)
    print("Frozen", path, sha, flush=True)
    tasks = [(root, source, r, ref, {"flat": records[r["folder"]]["poses"]}) for r, ref in pairs]
    with get_context("spawn").Pool(7, initializer=banks.initialize) as pool:
        rows = [batch[0] for batch in pool.imap(score_layers, tasks, chunksize=4)]
    save_json(dest / "frames.json", rows)
    result = dict(
        prediction_sha256=sha,
        frames_sha256=digest(dest / "frames.json"),
        layers=len(rows),
        scores=metrics(rows, methods),
    )
    save_json(dest / "comparison.json", result)
    print(
        dest,
        {k: (round(v["visible"] * 100, 3), v["zero"], v["below_10"]) for k, v in result["scores"].items()},
        flush=True,
    )
    return rows


def choose(scores):
    return min(RULES, key=lambda m: (scores[m]["zero"], -scores[m]["visible"]))


def develop():
    studies = {k: previous(k) for k in FOLDS}
    old = joint.read(arm.OUTPUT / "selection.json")
    rows = []
    source = {}
    for k, s in studies.items():
        if s["hashes"] != old["hashes"] or s["ratio"] != old["ratio"]:
            raise ValueError("Changed base models")
        other = next(f for f in FOLDS if f != k)
        models = fit([studies[other]])
        records = {}
        for block in s["blocks"]:
            expand(block, models, records)
        dest = OUTPUT / k
        fold = score(s["dataset"], s["dest"], dest, records, dict(trained_on=other))
        original = {r["folder"]: r for r in joint.read(s["dest"] / "frames.json")}
        for r in fold:
            for m in ("track", BASELINE):
                if r[m] != original[r["folder"]][m]:
                    raise ValueError("Previous result not reproduced")
        rows.extend(fold)
        source[k] = dict(
            predictions=s["predictions"], scores=s["scores"], fold=joint.read(dest / "comparison.json")
        )
    scores = metrics(rows)
    selected = choose(scores)
    models = fit(studies.values())
    state = {k: {name: v.tolist() for name, v in model.state_dict().items()} for k, model in models.items()}
    policy = dict(
        selected=selected,
        config=joint.read(CONFIG),
        hashes=old["hashes"],
        ratio=old["ratio"],
        source=source,
        scores=scores,
        state=state,
    )
    target = OUTPUT / "selection.json"
    if target.exists() and joint.read(target) != policy:
        raise ValueError("Selection already frozen")
    save_json(target, policy)
    print("Selected", selected, scores[selected], flush=True)


def review_policy():
    policy = joint.read(OUTPUT / "selection.json")
    x = []
    labels = []
    for k in FOLDS:
        s = previous(k)
        path = OUTPUT / k / "frames.json"
        if (
            digest(path) != policy["source"][k]["fold"]["frames_sha256"]
            or s["predictions"] != policy["source"][k]["predictions"]
        ):
            raise ValueError("Changed calibration data")
        scores = {r["folder"]: r[policy["selected"]]["visible"] for r in joint.read(path)}
        x.append(s["data"][0])
        for _, _, entries, *_ in s["blocks"]:
            labels.extend(min(scores[folder] for folder, _ in frame) for frame in entries)
    reviewer = calibrate(torch.cat(x), labels)
    reviewer["selection_sha256"] = digest(OUTPUT / "selection.json")
    path = OUTPUT / "reviewer.json"
    if path.exists() and joint.read(path) != reviewer:
        raise ValueError("Review threshold already frozen")
    save_json(path, reviewer)


def confirm(route=False):
    policy, reviewer, models = load_policy()
    output, config = (ROUTING_OUTPUT, ROUTING_CONFIG) if route else (OUTPUT, CONFIG)
    dataset = assemble(output, config)
    dest = output / "fresh-test"
    records = {}
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    for reference, paths, grip, axis, slices, entries in clip_inputs(dataset, dest, "flat"):
        poses, _, _ = proposals(reference, paths, grip, axis, slices, policy["ratio"], hashes)
        p, x = evidence(poses, [joint.image(path) for path in paths], axis, slices)
        arc = continue_arc(poses[BASELINE], p, dataset[1], slices)
        expand((p, x, entries, axis, grip, poses), models, records, reviewer, arc=arc, route=route)
    if hashes != policy["hashes"]:
        raise ValueError("Changed base models")
    frozen = dict(policy, reviewer=reviewer)
    if route:
        frozen["routing"] = joint.read(config)
    score(dataset, dest, dest, records, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "calibrate", "confirm", "routing"))
    args = parser.parse_args()
    torch.set_num_threads(1 if args.stage == "develop" else 2)
    if args.stage == "develop":
        develop()
    elif args.stage == "calibrate":
        review_policy()
    else:
        confirm(args.stage == "routing")
