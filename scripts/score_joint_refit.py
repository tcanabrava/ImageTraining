"""Score frozen in-memory body fits against prior tracks with identical equipment and visibility."""

import json
from hashlib import sha256
from pathlib import Path
from multiprocessing import get_context
from statistics import mean
import torch

from probe_joint_refit import ROOT, SHOULDER, read, digest, inputs
from measure_skeleton import pose
from measure_joint_grip import errors
from measure_temporal_palm import score_layers
import measure_orientation_banks as banks
import weapon_depth as depth

DEPTH = depth.ROOT


@torch.inference_mode()
def score(task):
    root, folder, reference, mesh, clip, rows = task
    neutral = clip["neutral"]
    source = reference["parts"][0]
    grip = source["origin"][:2]
    axis = source["axes"][0][:2]
    if mesh is not None:
        path = root / reference["folder"] / "unoccluded.png"
        if digest(path) != mesh["art"] or neutral != mesh["neutral"]:
            raise ValueError("Reference changed")
        rgb = depth.texture(banks.image(path))
    results = []
    for row in rows:
        k = row["folder"]
        t = int(row["pose"].rsplit("-", 1)[1])
        guides = {m: g[t] for m, g in clip["guides"].items()}
        poses = {m: pose(g, neutral, grip, axis) for m, g in guides.items()}
        if mesh is None:
            (result,) = score_layers((root, folder.parent, row, reference, {"flat": poses}))
        else:
            body = banks.cached(folder / Path(k).parent / "base.png")
            full = banks.image(root / k / "unoccluded.png")
            target = banks.visible_target(full, banks.image(root / k / "matte.png"))
            cat = row["category"]
            result = dict(folder=k, motion=row["clip"], view=row["view"])
            cache = {}
            for m, g in guides.items():
                key = tuple(tuple(v) for v in g)
                if key not in cache:
                    p = poses[m]
                    layer = depth.render(mesh["solid"], rgb, grip, neutral, p[:2], g)
                    visible = banks.apply_visibility(
                        banks.visibility, body, layer, cat, banks.CPU, banks.thresholds[cat]["threshold"]
                    )
                    cache[key] = dict(
                        visible=banks.silhouette_iou(visible, target),
                        amodal=banks.silhouette_iou(layer, full),
                        **errors(p[:4], row["parts"][0]),
                    )
                result[m] = cache[key]
        result["inside"] = any(a < t < b for a, b in clip["bridged"])
        results.append(result)
    return results


def stats(rows, methods):
    scores = {}
    for m in methods:
        scores[m] = {
            k: mean(r[m][k] for r in rows) for k in ("visible", "amodal", "grip_px", "degrees", "endpoint_px")
        }
        scores[m].update(
            misses=sum(r[m]["visible"] == 0 for r in rows), below_10=sum(r[m]["visible"] < 0.10 for r in rows)
        )
    return dict(layers=len(rows), scores=scores)


def paired(rows, method, candidate="joint"):
    gains = [r[candidate]["visible"] - r[method]["visible"] for r in rows]
    return dict(
        better=sum(x > 0 for x in gains),
        worse=sum(x < 0 for x in gains),
        worst=min(gains),
        worst_case=rows[gains.index(min(gains))]["folder"],
        new_misses=sum(r[candidate]["visible"] == 0 < r[method]["visible"] for r in rows),
        rescued=sum(r[method]["visible"] == 0 < r[candidate]["visible"] for r in rows),
    )


def study_data(study, clips, hashes):
    solid = study in ("shoulder", "designs", "reserved")
    if study in ("shoulder", "designs"):
        root = (SHOULDER if study == "shoulder" else DEPTH) / "fresh"
        folder = SHOULDER / "fresh-test/flat"
    else:
        root = (ROOT if study == "reserved" else Path("runs/blender-palm-" + study)) / "fresh"
        folder = inputs(study)[1]
    controls = {}
    meshes = {}
    if solid:
        dest = DEPTH / ("elbow" if study == "reserved" else study)
        predictions = dest / "predictions.json"
        meshes = read(predictions)["refs"]
        hashes[str(predictions)] = digest(predictions)
        files = {"shoulder": (dest / "frames.json", "solid"), "bridge": (dest / "gap.json", "solid")}
        if study == "reserved":
            files = {"shoulder": (dest / "diagnostic.json", "retry_solid")}
    else:
        files = {"shoulder": (ROOT / (study + "-shoulder") / "all.json", "shoulder")}
    for method, (path, key) in files.items():
        hashes[str(path)] = digest(path)
        controls[method] = {r["folder"]: r[key] for r in read(path)}
    path = root / "frames.json"
    hashes[str(path)] = digest(path)
    refs = {}
    grouped = {}
    for row in read(path)["frames"]:
        k, design = row["folder"].rsplit("/", 1)
        if row["reference"]:
            refs[(k.rsplit("/", 1)[0], design)] = row
        else:
            name = k.rsplit("-", 1)[0]
            grouped.setdefault((name, design), []).append(row)
    tasks = []
    for (name, design), rows in grouped.items():
        ref = refs[(name.rsplit("/", 1)[0], design)]
        tasks.append((root, folder, ref, meshes[ref["folder"]] if solid else None, clips[name], rows))
    return tasks, controls


def run(frozen, hashes, *, steady=False):
    primary = "steady" if steady else "joint"
    torch.set_num_threads(1)
    hashes = hashes.copy()
    for path in [
        Path("scripts/score_joint_refit.py"),
        banks.BASELINE,
        *[
            Path("scripts") / p
            for p in (
                "probe_joint_refit.py",
                "joint_refit.py",
                "skeleton_fit.py",
                "elbow_fit.py",
                "weapon_depth.py",
            )
        ],
    ]:
        hashes[str(path)] = digest(path)
    stamp = sha256(json.dumps(frozen, sort_keys=True, allow_nan=False).encode()).hexdigest()
    report = dict(hashes=hashes, predictions=stamp)
    with get_context("spawn").Pool(8, initializer=banks.initialize) as pool:
        for study in ("designs", "shoulder", "reserved", "radial", "gripgate"):
            clips = frozen["shoulder" if study == "designs" else study]
            tasks, controls = study_data(study, clips, hashes)
            rows = [r for group in pool.imap(score, tasks) for r in group]
            methods = list(next(iter(clips.values()))["guides"])
            result = stats(rows, methods)
            for m, expected in controls.items():
                if len(rows) != len(expected) or {r["folder"] for r in rows} != set(expected):
                    raise ValueError("Different frame sets")
                delta = [r[m]["visible"] - expected[r["folder"]]["visible"] for r in rows]
                if m == "shoulder" and any(delta):
                    raise ValueError(f"{study} baseline changed by {max(map(abs,delta))}")
                result[m + "_replay"] = dict(changed=sum(d != 0 for d in delta), delta=mean(delta))
            result.update(
                clips=len(clips),
                bridged={k: c["bridged"] for k, c in clips.items() if c["bridged"]},
                paired={m: paired(rows, m, primary) for m in methods if m != primary},
                versus_bridge={m: paired(rows, "bridge", m) for m in methods if m != "bridge"},
                motions={
                    motion: stats([r for r in rows if r["motion"] == motion], methods)
                    for motion in sorted({r["motion"] for r in rows})
                },
            )
            if result["bridged"]:
                for key, inside in [("gap", True), ("outside", False)]:
                    result[key] = stats([r for r in rows if r["inside"] == inside], methods)
            report[study] = result
            print(study, result["scores"], result.get("bridge_replay"), flush=True)
    Path(f"docs/benchmarks/blender-{primary}-refit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report
