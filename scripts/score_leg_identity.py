"""Measure anatomical leg identity on replays and on boots colored by side in Blender."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from foot_identity import assignments
from garment_skeleton import rig
from leg_identity import anchor_frame, link_legs, side_mask
from leg_track import rasterizer
from moving_legs import estimate
from project_boot_clip import tile
from project_boot_turn import build_body
from project_moving_boots import layers
from score_boot_turn import config, inputs
from score_foot_identity import fit
from score_garment_skeleton import read
from score_moving_legs import render
from turn_boot import blend, predict

REPLAYS = ("control", "turn", "pivot", "holdout", "confirm", "identity")
FRESH = ("crossing", "challenge", "stride", "bias")


def settings(name):
    if name in FRESH or name == "identity":
        return Path(f"configs/blender-turn-{name}.json")
    return config(name)


def fit_marked(job):
    root, b, v, refs, dest, targets, styles = job
    ref = refs[0]
    template = dict(np.load(root / "template.npz"))
    mesh = dict(np.load(root / "body.npz"))
    draw = rasterizer(root / "leg.so")
    q = rig(read(ref / "joints.json"), 96)
    source = tile(ref / "base.png")[..., 3]
    arts = {s: tile(ref / (s + ".png")) for s in styles}
    for art in arts.values():
        art[..., :3] = art[..., 3:]
    yaw, p, out = predict(template, mesh, draw, q, source, targets, arts)
    orig = estimate(template, draw, q, source, targets)["refined"] if yaw.any() else p
    data = dict(turn=p, single=orig)
    for s in styles:
        pairs = zip(layers(arts[s], q, orig), out[s]["combined"], strict=True)
        data[s] = np.stack([np.asarray(blend(a, b))[..., 3] for a, b in pairs])
    np.savez(root / (b + "_" + v + ".npz"), **data)
    print("predicted", b, v, flush=True)


def cache(root, marked):
    jobs = [(root, *i) for i in inputs(root, root)]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        if marked:
            list(pool.map(fit_marked, jobs))
        else:
            bare = [(r, f"{b}/{v}", refs[0], dest, t) for r, b, v, refs, dest, t, _ in jobs]
            for name, _, out in pool.map(fit, bare):
                np.savez(root / (name.replace("/", "_") + ".npz"), **out)


def side_scores(pred, actual):
    """Micro IoU across both anatomical classes. A wrong side is both a miss and a spill."""
    overlap = (pred > 0) & (actual > 0)
    correct = ((pred == actual) & overlap).sum()
    union = ((pred > 0) | (actual > 0)).sum()
    return dict(
        iou=float(correct / max(1, union + overlap.sum() - correct)),
        pair_iou=float(overlap.sum() / max(1, union)),
        wrong=int(overlap.sum() - correct),
        shared=int(overlap.sum()),
    )


def freeze(root, marked):
    stamp = sha256()
    frozen = []
    for body, view, refs, dest, _, styles in inputs(root, root):
        with np.load(root / f"{body}_{view}.npz") as f:
            models = assignments(f["turn"], f["single"])
            models["chain"], _ = link_legs(f["turn"], 0)
            models["linked"], _ = link_legs(f["turn"])
            models["guarded"], _ = link_legs(f["turn"], guard_ends=True)
            models["depth"], _ = link_legs(f["turn"], guard_ends=True, depth=True)
            for p in models.values():
                stamp.update(p.tobytes())
            masks = {}
            if marked:
                for s in styles:
                    alpha = f[s]
                    masks[s] = {}
                    for key, p in models.items():
                        m = np.stack([side_mask(a, q) for a, q in zip(alpha, p, strict=True)])
                        stamp.update(m.tobytes())
                        masks[s][key] = m
        frozen.append((f"{body}/{view}", dest, models, masks))
    print("Frozen", stamp.hexdigest(), flush=True)
    return frozen, stamp.hexdigest()


def orientation_stress(frozen):
    """Deliberately reverse every lower-leg label. Score only the other frames."""
    errors = {}
    for _, dest, models, _ in frozen:
        truth = np.stack([rig(read(d / "joints.json"), 96) for d in dest])
        p = models["turn"]
        i = anchor_frame(p)
        reversed_legs = p.copy()
        reversed_legs[:, 10:16] = p[:, [11, 10, 13, 12, 15, 14]]
        for key, source, kwargs in [
            ("reversed_guarded", reversed_legs, {}),
            ("reversed_depth", reversed_legs, dict(depth=True)),
            ("reversed_assisted", reversed_legs, dict(left_ankle=truth[i, 12])),
            ("original_wrong_ankle", p, dict(left_ankle=truth[i, 13])),
        ]:
            track, _ = link_legs(source, guard_ends=True, **kwargs)
            error = np.linalg.norm((track - truth)[:, 12:16], axis=-1).mean(1)
            errors.setdefault(key, []).extend(np.delete(error, i).tolist())
    return {k: float(np.mean(v)) for k, v in errors.items()}


def measure(frozen, study):
    rows = []
    for clip, dest, models, masks in frozen:
        truth = np.stack([rig(read(d / "joints.json"), 96) for d in dest])
        # Only this separate assisted diagnostic receives a target label. All automatic
        # positions and side masks were frozen before loading any target joint file.
        frame = anchor_frame(models["turn"])
        assisted, _ = link_legs(models["turn"], guard_ends=True, left_ankle=truth[frame, 12])
        models = dict(models, assisted=assisted)
        for i, d in enumerate(dest):
            row = dict(
                clip=clip, study=study, case=f"{study}/{clip}/{d.parent.name}", anchor=i == frame, scores={}
            )
            for k, p in models.items():
                dist = np.linalg.norm((p[i] - truth[i])[10:16], axis=-1)
                row["scores"][k] = dict(foot=float(dist[2:].mean()), knee=float(dist[:2].mean()), layers=[])
            for style, preds in masks.items():
                with Image.open(d / (style + ".png")) as im:
                    a = np.asarray(im.convert("RGBA"))
                actual = np.where(a[..., 3] < 128, 0, np.where(a[..., 0] > a[..., 2], 1, 2))
                assisted_mask = side_mask((preds["turn"][i] > 0).astype(np.uint8) * 255, assisted[i])
                row["scores"]["assisted"]["layers"].append(side_scores(assisted_mask, actual))
                for k, mask in preds.items():
                    row["scores"][k]["layers"].append(side_scores(mask[i], actual))
            rows.append(row)
    return rows


def summary(rows):
    result = {}
    for k in rows[0]["scores"]:
        values = [r["scores"][k] for r in rows]
        errors = np.array([v["foot"] for v in values])
        delta = errors - np.array([r["scores"]["turn"]["foot"] for r in rows])
        result[k] = dict(
            foot=float(errors.mean()),
            knee=float(np.mean([v["knee"] for v in values])),
            better=int((delta < 0).sum()),
            worse=int((delta > 0).sum()),
            over4=int((errors > 4).sum()),
            max_error=float(errors.max()),
            worst_case=rows[errors.argmax()]["case"],
        )
        layers = [layer for v in values for layer in v["layers"]]
        if layers:
            gain = np.array(
                [
                    layer["iou"] - old["iou"]
                    for v, r in zip(values, rows)
                    for layer, old in zip(v["layers"], r["scores"]["turn"]["layers"])
                ]
            )
            result[k].update(
                side_iou=float(np.mean([l["iou"] for l in layers])),
                pair_iou=float(np.mean([l["pair_iou"] for l in layers])),
                wrong_pixels=sum(l["wrong"] for l in layers),
                shared_pixels=sum(l["shared"] for l in layers),
                better_layers=int((gain > 0).sum()),
                worse_layers=int((gain < 0).sum()),
            )
    return dict(frames=len(rows), layers=sum(len(r["scores"]["turn"]["layers"]) for r in rows), scores=result)


def evaluate(root, study):
    frozen, stamp = freeze(root, study in FRESH)
    rows = measure(frozen, study)
    clips = {k: summary([r for r in rows if r["clip"] == k]) for k, *_ in frozen}
    for k, _, models, _ in frozen:
        clips[k]["anchor_frame"] = anchor_frame(models["turn"])
    if study in REPLAYS:
        identity = study == "identity"
        previous = read(
            Path("docs/benchmarks") / ("foot-identity.json" if identity else f"turn-{study}.json")
        )
        for k, r in clips.items():
            prior = previous["clips"][k] if identity else previous["pose"][k]["feet"]
            for method in ("single", "turn", "smooth", "agreed"):
                if not np.isclose(r["scores"][method]["foot"], prior[method]["labeled"], rtol=0, atol=1e-10):
                    raise ValueError(f"{study} {k} {method} baseline changed")
    return rows, dict(
        **summary(rows), clips=clips, predictions=stamp, orientation_stress=orientation_stress(frozen)
    )


def report(studies):
    rows = []
    results = {}
    for name, (group, stats) in studies.items():
        rows.extend(group)
        results[name] = stats
    files = [settings(s) for s in studies] + [
        Path("scripts") / s
        for s in (
            "score_leg_identity.py",
            "leg_identity.py",
            "score_foot_identity.py",
            "foot_identity.py",
            "render_moving_legs.py",
            "render_mpfb_clothes_expanded.py",
            "render_mpfb_clothes.py",
            "leg_track.py",
            "moving_legs.py",
            "turn_pose.py",
            "turn_boot.py",
            "score_boot_turn.py",
            "score_moving_legs.py",
            "project_boot_clip.py",
            "project_boot_turn.py",
            "project_moving_boots.py",
            "garment_skeleton.py",
            "boot_overlap.py",
            "leg_raster.cpp",
            "export_leg_template.py",
            "export_turn_body.py",
        )
    ]
    data = dict(
        development=summary([r for r in rows if r["study"] in REPLAYS]),
        initial_test=summary([r for r in rows if r["study"] in ("crossing", "challenge")]),
        followup=summary([r for r in rows if r["study"] in ("stride", "bias")]),
        followup_excluding_anchor=summary(
            [r for r in rows if r["study"] in ("stride", "bias") and not r["anchor"]]
        ),
        studies=results,
        hashes={str(p): sha256(p.read_bytes()).hexdigest() for p in files},
    )
    Path("docs/benchmarks/leg-identity.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["initial_test"], data["followup"])


if __name__ == "__main__":
    studies = {}
    for name in REPLAYS + FRESH:
        with tempfile.TemporaryDirectory(dir="/tmp") as work:
            root = Path(work) / name
            render(root, settings(name))
            build_body(root)
            cache(root, name in FRESH)
            studies[name] = evaluate(root, name)
    report(studies)
