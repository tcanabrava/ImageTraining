"""Separate pose errors from projection errors on the completed four-motion study."""

from multiprocessing import get_context
from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_depth as trial
from measure_consensus import metrics
from measure_depth import ROOT, banks, depth, digest, elbow, pose, read


@torch.inference_mode()
def evaluate(task):
    root, folder, r, item, source, guide, scale = task
    k = r["folder"]
    rgb = trial.texture(root / item["ref"] / "unoccluded.png", source["art"])
    body = banks.cached(folder / Path(k).parent / "base.png")
    full = banks.image(root / k / "unoccluded.png")
    target = banks.visible_target(full, banks.image(root / k / "matte.png"))
    corrected = pose(guide, source["neutral"], source["origin"], source["axis"])
    truth = r["parts"][0]
    axes = np.array(truth["axes"])
    axes[:, 2] *= scale
    result = {}
    for name, g, grip in [
        ("retry_solid", guide, corrected[:2]),
        ("true_solid", np.vstack(([0, 0, 0], axes)), truth["origin"][:2]),
    ]:
        layer = depth.render(source["solid"], rgb, source["origin"], source["neutral"], grip, g)
        category = r["category"]
        visible = banks.apply_visibility(
            banks.visibility, body, layer, category, banks.CPU, banks.thresholds[category]["threshold"]
        )
        result[name] = dict(
            visible=banks.silhouette_iou(visible, target), amodal=banks.silhouette_iou(layer, full)
        )
    return k, result


def run():
    data = trial.dataset("elbow")
    dest = ROOT / "elbow"
    score = read(Path("docs/benchmarks/blender-depth-elbow.json"))
    old = read(Path("docs/benchmarks/blender-elbow-shoulder.json"))["reserved"]
    oracle = read(Path("docs/benchmarks/blender-elbow-diagnostic.json"))
    paths = {
        dest / "predictions.json": score["predictions"],
        dest / "frames.json": score["frames"],
        elbow.ROOT / "reserved-shoulder.json": old["policy"]["tracks"],
        elbow.ROOT / "reserved-shoulder/all.json": old["frames"],
        elbow.ROOT / "diagnostic.json": oracle["frames"],
        Path(depth.__file__): score["policy"]["solver"],
        banks.BASELINE: score["policy"]["visibility"],
    }
    if any(digest(k) != v for k, v in paths.items()):
        raise ValueError("Changed inputs")
    previous = read(dest / "predictions.json")
    clips = read(elbow.ROOT / "reserved-shoulder.json")["clips"]
    tasks = []
    for row, _ in data[-1]:
        k = row["folder"]
        name, t = k.rsplit("/", 1)[0].rsplit("-", 1)
        item = previous["records"][k]
        tasks.append(
            (
                data[0],
                elbow.ROOT / "fresh-test/flat",
                row,
                item,
                previous["refs"][item["ref"]],
                clips[name]["guides"][int(t)],
                data[1] / data[2],
            )
        )
    with get_context("spawn").Pool(7, initializer=banks.initialize) as pool:
        results = dict(pool.imap(evaluate, tasks, chunksize=6))
    original = {r["folder"]: r["shoulder"] for r in read(elbow.ROOT / "reserved-shoulder/all.json")}
    known = {r["folder"]: r["rig_basis"] for r in read(elbow.ROOT / "diagnostic.json")}
    rows = read(dest / "frames.json")
    for row in rows:
        k = row["folder"]
        row.update(results[k])
        for method, src in (("retry_affine", original), ("true_affine", known)):
            row[method] = {m: src[k][m] for m in ("visible", "amodal")}
    methods = ("affine", "solid", "retry_affine", "retry_solid", "true_affine", "true_solid")
    save_json(dest / "diagnostic.json", rows)
    summary = dict(
        script=digest(Path(__file__)),
        hashes={str(k): v for k, v in paths.items()},
        frames=digest(dest / "diagnostic.json"),
        scores=metrics(rows, methods),
        pairs={m: trial.compare(rows, m, m.replace("affine", "solid")) for m in methods[::2]},
        added_misses=[
            dict(
                folder=r["folder"],
                retry_grip_px=original[r["folder"]]["grip_px"],
                before=r["affine"]["visible"],
                retry=r["retry_solid"]["visible"],
            )
            for r in rows
            if r["solid"]["visible"] == 0 < r["affine"]["visible"]
        ],
    )
    save_json(Path("docs/benchmarks/blender-depth-probe.json"), summary)
    print(summary["scores"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
