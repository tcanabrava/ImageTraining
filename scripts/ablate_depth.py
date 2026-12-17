"""How much do we gain over choosing one of two unoptimized solids by neutral IoU?"""

from multiprocessing import get_context
from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_depth as trial
from measure_depth import ROOT, banks, depth, digest, read


def choose(path, ref, category):
    neutral = ref["neutral"]
    grip = ref["origin"]
    length = np.linalg.norm(ref["axis"]) / max(np.linalg.norm(depth.basis(neutral)[0, :2]), 1e-6)
    diameter = 0.03 * np.linalg.norm(neutral[1])
    rgb = trial.texture(path, ref["art"])
    options = []
    for variant in ((1.0, 1.8) if category == "sword" else (1, 2)):
        parts, prior, *_ = depth.model(category, length, diameter, variant)
        pieces = parts(prior)
        mesh = dict(vertices=np.vstack(pieces).tolist(), faces=depth.triangles(pieces).tolist())
        screen = depth.render(mesh, rgb, grip, neutral, grip, neutral)
        options.append(dict(mesh=mesh, variant=variant, iou=banks.silhouette_iou(banks.cached(path), screen)))
    return max(options, key=lambda x: x["iou"])


@torch.inference_mode()
def score(task):
    root, folder, row, item, ref, mesh = task
    k = row["folder"]
    rgb = trial.texture(root / item["ref"] / "unoccluded.png", ref["art"])
    layer = depth.render(mesh, rgb, ref["origin"], ref["neutral"], item["pose"][:2], item["guide"])
    body = banks.cached(folder / Path(k).parent / "base.png")
    category = row["category"]
    visible = banks.apply_visibility(
        banks.visibility, body, layer, category, banks.CPU, banks.thresholds[category]["threshold"]
    )
    full = banks.image(root / k / "unoccluded.png")
    target = banks.visible_target(full, banks.image(root / k / "matte.png"))
    return dict(visible=banks.silhouette_iou(visible, target), amodal=banks.silhouette_iou(layer, full))


def run():
    report = dict(script=digest(Path(__file__)))
    with get_context("spawn").Pool(7, initializer=banks.initialize) as pool:
        for study in trial.STUDIES:
            dest = ROOT / study
            test = read(Path(f"docs/benchmarks/blender-depth-{study}.json"))
            if any(
                digest(path) != value
                for path, value in [
                    (dest / "predictions.json", test["predictions"]),
                    (dest / "frames.json", test["frames"]),
                    (Path(depth.__file__), test["policy"]["solver"]),
                    (Path("scripts/weapon_raster.cpp"), test["policy"]["raster"]),
                    (banks.BASELINE, test["policy"]["visibility"]),
                ]
            ):
                raise ValueError("Inputs changed")
            frozen = read(dest / "predictions.json")
            rows = read(dest / "frames.json")
            root = trial.dataset(study)[0]
            folder = trial.prior(study)[-1]
            refs = frozen["refs"]
            options = {}
            for row in rows:
                key = frozen["records"][row["folder"]]["ref"]
                if key not in options:
                    options[key] = choose(root / key / "unoccluded.png", refs[key], row["category"])
            path = dest / "prior.json"
            save_json(path, options)
            options = read(path)
            tasks = []
            for row in rows:
                item = frozen["records"][row["folder"]]
                key = item["ref"]
                tasks.append((root, folder, row, item, refs[key], options[key]["mesh"]))
            for row, values in zip(rows, pool.imap(score, tasks, chunksize=8), strict=True):
                row["prior"] = values
            save_json(dest / "prior-frames.json", rows)
            scores = trial.metrics(rows, ("affine", "prior", "solid"))
            report[study] = dict(
                predictions=test["predictions"],
                priors=digest(path),
                frames=digest(dest / "prior-frames.json"),
                scores=scores,
                paired=trial.compare(rows, "prior", "solid"),
            )
            print(study, scores["prior"], flush=True)
    save_json(Path("docs/benchmarks/blender-depth-prior.json"), report)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
