"""Freeze temporal estimates on ordered clips before opening any target layers."""

import argparse
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_joint_grip import errors
from measure_palm_anatomy import digest, fresh, summary
import palm_projection as previous
from refine_palm import two_mark_source, projected_guide
from temporal_palm import CONFIG, OUTPUT, observe, options, flat
import train_joint_grip as joint

STYLES = ("studio", "flat")
CONTROLS = ("legacy", "standard", "individual")
FUSED = ("independent", "track", "uniform", "adaptive", "strong")


def body_path(path, dest, style, root):
    if style == "studio":
        return path
    target = dest / "flat" / path.relative_to(root)
    target.parent.mkdir(exist_ok=True, parents=True)
    flat(joint.image(path)).save(target)
    return target


def group_clips(root, pairs):
    # Compute each clean frame once. The two designs use the same normalized source orientation.
    groups = defaultdict(dict)
    for row, ref in pairs:
        groups[joint.base_path(root, ref)].setdefault(row["clip"], {}).setdefault(
            joint.base_path(root, row), []
        ).append((row["folder"], ref["parts"][0]))
    return groups


def scale_marks(part, axis, grip, shared):
    other = np.array(part["axes"][0][:2])
    ratio = float(np.linalg.norm(other) / np.linalg.norm(axis))
    if not np.allclose(other, ratio * axis, atol=0.001) or not np.allclose(
        part["origin"][:2], grip, atol=0.001
    ):
        raise ValueError("Inconsistent source marks")
    return {m: [*p[:2], p[2] * ratio, p[3] * ratio, *p[4:]] for m, p in shared.items()}


def clip_inputs(dataset, dest, style):
    root, _, _, pairs = dataset
    for reference, clips in group_clips(root, pairs).items():
        ordered = [(path, entries) for frames in clips.values() for path, entries in frames.items()]
        paths = [body_path(p, dest, style, root) for p, _ in ordered]
        source = body_path(reference, dest, style, root)
        first = ordered[0][1][0][1]
        grip = first["origin"][:2]
        axis = np.array(first["axes"][0][:2])
        slices = []
        start = 0
        for frames in clips.values():
            indices = [int(p.parent.name.split("-")[-1]) for p in frames]
            if indices != list(range(len(frames))):
                raise ValueError("Missing or unordered phase")
            slices.append(slice(start, start + len(frames)))
            start += len(frames)
        yield source, paths, grip, axis, slices, [entries for _, entries in ordered]


def infer(dataset, dest, style, cfg, hashes):
    size = dataset[1]
    result = {}
    for source, paths, grip, axis, slices, entries_by_frame in clip_inputs(dataset, dest, style):
        estimates = [
            observe(
                source,
                paths,
                grip,
                np.add(grip, axis),
                seed,
                "silhouette" if style == "flat" else "large",
                hashes,
                controls=True,
            )
            for seed in cfg["seeds"]
        ]
        for sl in slices:
            fused = options(
                np.stack([v["grips"][sl] for v in estimates]),
                np.stack([v["bases"][sl] for v in estimates]),
                np.stack([v["neutral"] for v in estimates]),
                axis,
                size,
            )
            for i, entries in enumerate(entries_by_frame[sl]):
                shared = {m: v[i] for m, v in fused.items()}
                for seed, obs in zip(cfg["seeds"], estimates, strict=True):
                    for key in CONTROLS:
                        shared[f"{key}_{seed}"] = obs[key][sl.start + i]
                for folder, part in entries:
                    result[folder] = scale_marks(part, axis, grip, shared)
    return result


@torch.inference_mode()
def score_layers(task):
    root, dest, row, ref, records = task
    key = row["folder"]
    cat = row["category"]
    art = banks.cached(root / ref["folder"] / "unoccluded.png")
    full = banks.image(root / key / "unoccluded.png")
    target = banks.visible_target(full, banks.image(root / key / "matte.png"))
    source = two_mark_source(ref["parts"][0])
    rows = []
    for style, poses in records.items():
        body = banks.cached(joint.base_path(root if style == "studio" else dest / "flat", row))
        cache = {}
        result = dict(
            folder=key,
            style=style,
            motion=row["clip"],
            **{k: row[k] for k in ("body", "category", "view", "pose")},
        )
        for name, p in poses.items():
            if tuple(p) not in cache:
                layer = banks.affine_fit(art, source, projected_guide(p))
                visible = banks.apply_visibility(
                    banks.visibility, body, layer, cat, banks.CPU, banks.thresholds[cat]["threshold"]
                )
                cache[tuple(p)] = dict(
                    visible=banks.silhouette_iou(visible, target),
                    amodal=banks.silhouette_iou(layer, full),
                    **errors(p[:4], row["parts"][0]),
                )
            result[name] = cache[tuple(p)]
        rows.append(result)
    return rows


def score(task):
    rows = score_layers(task)
    for result in rows:
        for control in CONTROLS:
            draws = [r for k, r in result.items() if k.startswith(control + "_")]
            result[control] = {k: mean(r[k] for r in draws) for k in draws[0]}
    return rows


def metrics(rows, methods):
    data = summary(rows, methods)
    for m in CONTROLS:
        if m in data:
            # Individual misses are counted per prediction and recorded separately.
            del data[m]["zero"]
    return data


def develop(stage, policy=None):
    dest = OUTPUT / stage
    cfg = joint.read(CONFIG)
    dataset = fresh(cfg, OUTPUT) if policy else fresh(joint.read(previous.CONFIG), previous.OUTPUT)
    root, size, scale, pairs = dataset
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    records = {}
    for style in STYLES:
        records[style] = infer(dataset, dest, style, cfg, hashes)
        print(stage, style, len(records[style]), flush=True)
    if policy and (policy["config"] != cfg or policy["hashes"] != hashes):
        raise ValueError("Protocol or model changed")
    path = dest / "predictions.json"
    save_json(path, dict(records=records, config=cfg, hashes=hashes, policy=policy))
    sha = digest(path)
    print("Predictions frozen", sha, flush=True)
    tasks = [
        (root, dest, r, ref, {style: poses[r["folder"]] for style, poses in records.items()})
        for r, ref in pairs
    ]
    rows = []
    with get_context("spawn").Pool(6, initializer=banks.initialize) as pool:
        for i, batch in enumerate(pool.imap(score, tasks, chunksize=3), 1):
            rows.extend(batch)
            if i % 180 == 0:
                print(stage, i, flush=True)
    save_json(dest / "frames.json", rows)
    methods = [*CONTROLS, *next(iter(records["studio"].values()))]
    report = dict(
        prediction_sha256=sha, policy=policy, observations=len(rows), overall=metrics(rows, methods)
    )
    for k in ("style", "motion", "category", "view", "body"):
        report[k] = {
            v: metrics([r for r in rows if r[k] == v], methods) for v in sorted({r[k] for r in rows})
        }
    save_json(dest / "comparison.json", report)
    for style, values in report["style"].items():
        print(style, {k: round(v["visible"] * 100, 3) for k, v in values.items()}, flush=True)


def select():
    path = OUTPUT / "development/predictions.json"
    report = joint.read(OUTPUT / "development/comparison.json")
    frozen = joint.read(path)
    if report["prediction_sha256"] != digest(path) or frozen["config"] != joint.read(CONFIG):
        raise ValueError("Stale development scores")
    for p, h in frozen["hashes"].items():
        if digest(Path(p)) != h:
            raise ValueError("Changed weights")
    scores = {k: v["visible"] for k, v in report["overall"].items() if k in FUSED}
    if set(scores) != set(FUSED):
        raise ValueError("Missing candidate")
    selected = max(scores, key=scores.get)
    policy = dict(
        selected=selected,
        temporal=max(FUSED[1:], key=scores.get),
        scores=scores,
        hashes=frozen["hashes"],
        config=frozen["config"],
        development_sha256=digest(path),
    )
    target = OUTPUT / "selection.json"
    if target.exists() and joint.read(target) != policy:
        raise ValueError("Selection already frozen")
    save_json(target, policy)
    print("Selected", selected, scores, flush=True)
    return policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "select", "confirmation"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "development":
        develop(args.stage)
    else:
        policy = select()
        if args.stage == "confirmation":
            develop(args.stage, policy)
