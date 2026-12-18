"""Score a fixed routing rule, then inspect true ankle order for diagnostics."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from boot_crossing import ambiguous, reassign
from score_boot_fit import CHECKPOINT, frozen_frames, learned_model, predict
from score_garment_skeleton import metrics, scores, appearance, read
from garment_skeleton import rig, warp
from boot_fit import ROOT, split_warp
from project_garment import premult, straight
from equipment_fitter.data import rgba


def summary(rows):
    result = scores(rows)
    for m in ("corrected", "mixed", "unet", "corrected_mix"):
        delta = [r["iou"]["route"] - r["iou"][m] for r in rows]
        result["versus_" + m] = dict(
            better=sum(x > 0 for x in delta),
            worse=sum(x < 0 for x in delta),
            worst=min(delta),
            case=rows[delta.index(min(delta))]["case"],
        )
    result["appearance"] = {
        m: {k: mean(r["appearance"][m][k] for r in rows) for k in ("premult_mae", "boundary_f1")}
        for m in ("mixed", "corrected", "route")
    }
    return result


@torch.inference_mode()
def test_crossing(root, path):
    torch.set_num_threads(1)
    meta = read(root / "poses.json")
    frames = list(frozen_frames(root, meta, True))
    model = learned_model()
    predictions = []
    for body, view, pose, j, ref, dest, source, target, q, p, c, canonical in frames:
        route = ambiguous(q, c, canonical)
        for style in meta["styles"]:
            art = rgba(ref / (style + ".png"))
            original = premult(predict(model, source, target, art))
            a = premult(art)
            old = warp(a, q, p, "boots")
            projected = split_warp(a, q, c)
            models = dict(
                unet=original,
                corrected=projected,
                mixed=(old + original) / 2,
                corrected_mix=(projected + original) / 2,
                route=original if route else projected,
                canonical=split_warp(a, q, canonical),
                reassigned=split_warp(a, q, reassign(p, canonical)),
            )
            predictions.append((body, view, pose, style, dest, q, route, models))
    stamp = sha256()
    for *_, models in predictions:
        for image in models.values():
            stamp.update(image.tobytes())
    print("Frozen", stamp.hexdigest(), flush=True)
    rows = []
    for body, view, pose, style, dest, q, route, models in predictions:
        true = rig(read(dest / "joints.json"), 96)
        crossing = (q[12, 0] - q[13, 0]) * (true[12, 0] - true[13, 0]) < 0
        truth = rgba(dest / (style + ".png"))
        y = premult(truth)[..., 3]
        rows.append(
            dict(
                case=f"{body}/{view}/{pose}/{style}",
                body=body,
                pose=pose,
                view=view,
                style=style,
                crossing="crossed" if crossing else "ordered",
                choice="unet" if route else "corrected",
                iou={k: metrics(v[..., 3], y) for k, v in models.items()},
                appearance={
                    m: appearance(straight(models[m]), truth) for m in ("route", "mixed", "corrected")
                },
            )
        )
    result = summary(rows)
    result.update(frames=len(frames), predictions=stamp.hexdigest())
    for key in ("style", "view", "body", "pose", "crossing", "choice"):
        result[key] = {v: summary([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    result["joint_counts"] = {
        name: {
            choice: len(
                {
                    (r["body"], r["pose"], r["view"])
                    for r in rows
                    if r["crossing"] == name and r["choice"] == choice
                }
            )
            for choice in ("unet", "corrected")
        }
        for name in ("crossed", "ordered")
    }
    files = [
        CHECKPOINT,
        path,
        Path("scripts/project_garment.py"),
        Path("scripts/garment_skeleton.py"),
        ROOT / "poses.json",
        Path("scripts/score_garment_skeleton.py"),
        *sorted(Path("scripts").glob("*boot_*.py")),
    ]
    result["hashes"] = {str(p): sha256(p.read_bytes()).hexdigest() for p in files}
    output = Path("docs/benchmarks") / path.name.removeprefix("blender-")
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["scores"], result["joint_counts"], flush=True)
