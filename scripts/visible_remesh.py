"""Replay the three remaining bodies with estimated tracks and body occlusion."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import json
import numpy as np
import torch

import measure_orientation_banks as banks
from probe_remesh import rebuild, record, pilot, depth, variants, correct, RESOLUTION

METHODS = ("affine", "parametric", "aligned", "metric")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def measure(root, row, scale, shape, saved, targets):
    neutral = saved["neutral"]
    ref = dict(axes=depth.basis(neutral), grip=saved["origin"])
    path = root / row["folder"] / "unoccluded.png"
    if digest(path) != saved["art"]:
        raise ValueError("Reference changed")
    art = banks.image(path)
    rgb = depth.texture(art)
    alpha = art.getchannel("A")
    box = alpha.point(lambda x: 255 if x >= 128 else 0).getbbox()
    faces = np.array(shape["faces"], np.int32)
    camera = np.array(shape["vertices"]) @ record(row, scale)["axes"]
    raw = camera[:, [2, 0, 1]] * [-1, 1, -1]
    initial = pilot.register((raw - raw.mean(0)) / np.ptp(raw, axis=0).max(), ref, box)
    aligned = variants(initial, faces, ref, np.array(alpha))["aligned"]
    corrected = correct(initial, aligned, faces, ref, np.array(alpha))["metric"]
    candidates = dict(
        parametric=saved["solid"],
        aligned=dict(vertices=aligned, faces=faces),
        metric=dict(vertices=corrected, faces=faces),
    )
    category = row["category"]
    rows = []
    for key, item, previous in targets:
        body = banks.cached(Path("runs/blender-shoulder/fresh-test/flat") / Path(key).parent / "base.png")
        target = banks.visible_target(
            banks.image(root / key / "unoccluded.png"), banks.image(root / key / "matte.png")
        )
        scores = dict(affine=previous["affine"]["visible"])
        for method, mesh in candidates.items():
            layer = depth.render(mesh, rgb, ref["grip"], neutral, item["pose"][:2], item["guide"])
            visible = banks.apply_visibility(
                banks.visibility, body, layer, category, banks.CPU, banks.thresholds[category]["threshold"]
            )
            scores[method] = banks.silhouette_iou(visible, target)
        if scores["parametric"] != previous["solid"]["visible"]:
            raise ValueError(f"Different control for {key}")
        rows.append(dict(folder=key, design=row["name"], body=row["body"], view=row["view"], **scores))
    return rows


def summary(rows):
    a = np.array([[r[m] for m in METHODS] for r in rows])

    def values(x):
        return dict(zip(METHODS, x.tolist()))

    comparisons = {}
    for m in ["parametric", "aligned"]:
        delta = a[:, -1] - a[:, METHODS.index(m)]
        comparisons[m] = dict(
            better=int((delta > 0).sum()),
            worse=int((delta < 0).sum()),
            worst=float(delta.min()),
            worst_layer=rows[delta.argmin()]["folder"],
            new_misses=sum(r["metric"] == 0 < r[m] for r in rows),
            rescues=sum(r[m] == 0 < r["metric"] for r in rows),
        )
    return dict(
        n=len(rows),
        visible=values(a.mean(0)),
        misses=values((a == 0).sum(0)),
        below_10=values((a < 0.10).sum(0)),
        paired=comparisons,
    )


def run():
    shapes = rebuild()
    tasks = []
    paths = [
        Path("scripts") / p
        for p in [
            "visible_remesh.py",
            "fit_proportions.py",
            "probe_remesh.py",
            "remesh_registration.py",
            "mesh_registration.py",
            "weapon_depth.py",
            "weapon_raster.cpp",
        ]
    ]
    with ProcessPoolExecutor(
        max_workers=3, mp_context=get_context("spawn"), initializer=banks.initialize
    ) as pool:
        for study, source in [("designs", "depth"), ("shoulder", "shoulder")]:
            root = Path(f"runs/blender-{source}/fresh")
            dest = Path("runs/blender-depth") / study
            path = Path(f"docs/benchmarks/blender-depth-{study}.json")
            paths.append(path)
            bench = json.loads(path.read_text())
            if digest(banks.BASELINE) != bench["policy"]["visibility"]:
                raise ValueError("Visibility weights changed")
            for key in ["predictions", "frames"]:
                if digest(dest / f"{key}.json") != bench[key]:
                    raise ValueError("Frozen experiment changed")
            frozen = json.loads((dest / "predictions.json").read_text())
            previous = {r["folder"]: r for r in json.loads((dest / "frames.json").read_text())}
            data = json.loads((root / "frames.json").read_text())
            scale = data["size"] / data["ortho_scale"]
            for row in data["frames"]:
                if row["body"] == "fresh-3" or not row["reference"]:
                    continue
                key = row["folder"]
                targets = [(k, v, previous[k]) for k, v in frozen["records"].items() if v["ref"] == key]
                tasks.append(
                    pool.submit(measure, root, row, scale, shapes[row["name"]], frozen["refs"][key], targets)
                )
        rows = [r for job in tasks for r in job.result()]
    if len(rows) != 1440 or len({r["folder"] for r in rows}) != 1440:
        raise ValueError("Expected 1,440 unique layers")
    report = dict(resolution=RESOLUTION, hashes={str(p): digest(p) for p in paths}, all=summary(rows))
    for k in ["design", "body", "view"]:
        report[k] = {v: summary([r for r in rows if r[k] == v]) for v in sorted({r[k] for r in rows})}
    print(report["all"])
    Path("docs/benchmarks/blender-remesh-visible.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
