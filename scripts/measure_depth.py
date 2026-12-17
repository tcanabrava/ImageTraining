"""Fit neutral solids once, freeze the inputs, then compare renders at fixed poses."""

import argparse
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
import weapon_depth as depth
import confirm_shoulder as shoulder
import solve_elbow as elbow
from measure_consensus import assemble, banks, metrics
from measure_joint_grip import errors
from measure_palm_anatomy import fresh, digest
from measure_skeleton import pose
from palm_review import alpha, encode, write_review
from refine_palm import projected_guide, two_mark_source
from report_temporal_palm import compare
from train_joint_grip import read

ROOT = depth.ROOT
STUDIES = ("elbow", "shoulder", "designs")
METHODS = ("affine", "planar", "flattened", "solid")


def dataset(study):
    if study == "elbow":
        return fresh(read(elbow.CONFIG), elbow.ROOT)
    if study == "shoulder":
        return fresh(read(shoulder.CONFIG), shoulder.ROOT)
    cfg = read(Path("configs/blender-depth.json"))
    base = Path(cfg.pop("base"))
    if base != shoulder.CONFIG:
        raise ValueError("Expected the same shoulder motions")
    path = ROOT / "config.json"
    save_json(path, read(base) | cfg)
    return assemble(ROOT, path)


def prior(study):
    if study == "elbow":
        base = read(elbow.ROOT / "base.json")["clips"]
        path = elbow.ROOT / "reserved.json"
        records = read(path)["clips"]
        if read(elbow.ROOT / "reserved/predictions.json")["policy"]["tracks"] != digest(path):
            raise ValueError("Changed arm tracks")
        for name, c in base.items():
            c["estimates"] = records[name]["estimates"]
        return base, "path", elbow.ROOT / "reserved", elbow.ROOT / "fresh-test/flat"
    path = shoulder.ROOT / "tracks.json"
    old = shoulder.ROOT / "fresh-test"
    if read(old / "predictions.json")["policy"]["tracks"] != digest(path):
        raise ValueError("Changed shoulder tracks")
    return read(path)["clips"], "shoulder", old, old / "flat"


def fit_reference(task):
    path, grip, axis, neutral, category = task
    art = banks.image(path)
    return dict(
        art=digest(path),
        origin=grip,
        axis=axis,
        neutral=neutral,
        solid=depth.reconstruct(art, grip, axis, neutral, category),
        planar=depth.reconstruct(art, grip, axis, neutral, category, planar=True),
    )


def freeze(data, study, dest):
    root, _, _, pairs = data
    clips, method, old, folder = prior(study)
    benchmarks = read(old / "comparison.json")
    if (
        digest(old / "predictions.json") != benchmarks["prediction_sha256"]
        or digest(old / "frames.json") != benchmarks["frames_sha256"]
    ):
        raise ValueError("Changed original scores")
    tasks = {}
    records = {}
    checked = set()
    for r, ref in pairs:
        k = r["folder"]
        name, t = k.rsplit("/", 1)[0].rsplit("-", 1)
        c = clips[name]
        refkey = ref["folder"]
        source = ref["parts"][0]
        grip = source["origin"][:2]
        axis = source["axes"][0][:2]
        task = (root / refkey / "unoccluded.png", grip, axis, c["neutral"], r["category"])
        if tasks.setdefault(refkey, task) != task:
            raise ValueError("Inconsistent source or neutral fit")
        if study == "designs":
            for key in (k, refkey):
                rel = Path(key).parent / "base.png"
                if rel not in checked:
                    if not np.array_equal(alpha(banks.image(root / rel)), alpha(banks.image(folder / rel))):
                        raise ValueError("New render changed original character")
                    checked.add(rel)
        guide = c["estimates"][method]["guides"][int(t)]
        records[k] = dict(ref=refkey, pose=pose(guide, c["neutral"], grip, axis), guide=guide)
    with get_context("spawn").Pool(6) as pool:
        refs = dict(zip(tasks, pool.imap(fit_reference, tasks.values()), strict=True))
    policy = dict(
        solver=digest(Path(depth.__file__)),
        raster=digest(Path("scripts/weapon_raster.cpp")),
        script=digest(Path(__file__)),
        visibility=digest(banks.BASELINE),
        manifest=digest(root / "frames.json"),
        baseline=benchmarks["prediction_sha256"],
        pose=method,
        verified_body_masks=len(checked),
    )
    path = dest / "predictions.json"
    save_json(path, dict(policy=policy, refs=refs, records=records))
    print("Frozen", path, digest(path), flush=True)
    return path, folder, old


@lru_cache(maxsize=24)
def texture(path, stamp):
    if stamp != digest(path):
        raise ValueError("Changed source image")
    return depth.texture(banks.cached(path))


@torch.inference_mode()
def evaluate(task):
    root, folder, r, item, source = task
    k = r["folder"]
    category = r["category"]
    p = item["pose"]
    artpath = root / item["ref"] / "unoccluded.png"
    rgb = texture(artpath, source["art"])
    body = banks.cached(folder / Path(k).parent / "base.png")
    full = banks.image(root / k / "unoccluded.png")
    target = banks.visible_target(full, banks.image(root / k / "matte.png"))
    scores = dict(
        folder=k,
        body=r["body"],
        view=r["view"],
        motion=r["clip"],
        pose=r["pose"],
        category=category,
        design=r["name"],
        normal=abs(float(depth.basis(item["guide"])[2, 2])),
    )
    options = []
    marks = two_mark_source(dict(origin=source["origin"], axes=[source["axis"]]))
    for method in METHODS:
        if method == "affine":
            layer = banks.affine_fit(banks.cached(artpath), marks, projected_guide(p))
        else:
            mesh = source["planar" if method == "planar" else "solid"]
            layer = depth.render(
                mesh, rgb, source["origin"], source["neutral"], p[:2], item["guide"], flat=method != "solid"
            )
        visible = banks.apply_visibility(
            banks.visibility, body, layer, category, banks.CPU, banks.thresholds[category]["threshold"]
        )
        values = dict(visible=banks.silhouette_iou(visible, target), amodal=banks.silhouette_iou(layer, full))
        scores[method] = values
        if method in ("affine", "solid"):
            options.append(
                dict(
                    bits=encode(alpha(visible) >= 128), pose=p, metrics=values | errors(p[:4], r["parts"][0])
                )
            )
    frame = dict(
        key=k,
        body=r["body"],
        view=r["view"],
        motion=r["clip"],
        design=r["name"],
        seed="fixed",
        options=options,
    )
    return scores, frame, encode(alpha(body) >= 128), encode(alpha(target) >= 128)


def summarize(rows):
    groups = {}
    for r in rows:
        for key in (
            r["category"],
            r["design"],
            r["view"],
            r["motion"],
            r["body"],
            "edge" if r["normal"] < 0.25 else "other",
        ):
            groups.setdefault(key, []).append(r)
    return dict(
        layers=len(rows),
        scores=metrics(rows, METHODS),
        groups={k: dict(layers=len(v), scores=metrics(v, METHODS)) for k, v in groups.items()},
        paired={
            m: compare(rows, m, "solid")
            | dict(
                rescued=sum(r[m]["visible"] == 0 < r["solid"]["visible"] for r in rows),
                new_misses=sum(r["solid"]["visible"] == 0 < r[m]["visible"] for r in rows),
            )
            for m in METHODS[:-1]
        },
    )


def run(study):
    data = dataset(study)
    dest = ROOT / study
    dest.mkdir(exist_ok=True, parents=True)
    path, folder, old = freeze(data, study, dest)
    stamp = digest(path)
    saved = read(path)
    tasks = []
    for r, _ in data[-1]:
        item = saved["records"][r["folder"]]
        tasks.append((data[0], folder, r, item, saved["refs"][item["ref"]]))
    rows = []
    review = dict(
        size=data[1],
        baseline="Affine warp",
        method="Fitted solid",
        caption="Same palm motion, different weapon projection",
        frames=[],
        masks={},
    )
    with get_context("spawn").Pool(7, initializer=banks.initialize) as pool:
        for scores, frame, body, target in pool.imap(evaluate, tasks, chunksize=6):
            rows.append(scores)
            review["frames"].append(frame)
            key = frame["key"]
            review["masks"][key.rsplit("/", 1)[0]] = body
            review["masks"][key] = target
    if stamp != digest(path):
        raise ValueError("Changed predictions")
    if study != "designs":
        previous = {r["folder"]: r[saved["policy"]["pose"]] for r in read(old / "frames.json")}
        if any(previous[r["folder"]][k] != v for r in rows for k, v in r["affine"].items()):
            raise ValueError("Original affine score changed")
    save_json(dest / "frames.json", rows)
    summary = summarize(rows)
    save_json(
        Path(f"docs/benchmarks/blender-depth-{study}.json"),
        dict(policy=saved["policy"], predictions=stamp, frames=digest(dest / "frames.json"), **summary),
    )
    write_review(review, dest / "review.html")
    print(study, summary["scores"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    run(parser.parse_args().study)
