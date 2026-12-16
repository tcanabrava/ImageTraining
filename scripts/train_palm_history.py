"""Fit matched static and temporal corrections on frozen outputs from earlier studies."""

from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_palm_anatomy import digest, fresh
from measure_restart import bounded
from measure_temporal_palm import clip_inputs
from palm_coast import coast
import palm_context as ctx
import palm_history as hist
from palm_residual import error
from report_pause import load
from train_joint_grip import image, read

SOURCES = ("pause", "bidirectional", "pace", "bounded", "restart", "cap")


def samples(name):
    output = Path("runs/blender-palm-" + name)
    cfg = read(Path("configs") / (output.name + ".json"))
    data = fresh(cfg, output)
    test, saved, _ = load(output)
    if saved["policy"]["context"] != digest(ctx.MODEL):
        raise ValueError("Different context predictor")
    records = saved["records"]
    pairs = [p for p in data[-1] if p[0]["folder"] in records]
    if len(pairs) != len(records):
        raise ValueError("Missing frames")
    truth = {r["folder"]: r["parts"][0] for r, _ in pairs}
    xs, ys = [], []
    for _, paths, grip, axis, clips, entries in clip_inputs(
        (*data[:-1], pairs), output / "fresh-test", "studio"
    ):
        for sl in clips:
            images = [image(p) for p in paths[sl]]
            keys = [frame[0][0] for frame in entries[sl]]
            if name == "cap":
                fitted = np.stack([records[k]["poses"]["cap"] for k in keys])
            else:
                key = "direct_short" if name == "restart" else "direct"
                direct = np.stack([records[k]["poses"][key] for k in keys])
                risk = np.array([records[k]["review_score"] for k in keys])
                fitted = coast(direct, bounded(direct, images), images, risk, [slice(None)], cap=True)
            xs.append(hist.describe(fitted, images, grip, axis))
            ys.extend(error(p, truth[k], data[1]) for p, k in zip(fitted, keys, strict=True))
    print(name, len(ys), flush=True)
    return (
        np.concatenate(xs),
        np.stack(ys),
        dict(frames=len(ys), predictions=test["prediction_sha256"], manifest=digest(data[0] / "frames.json")),
    )


def run():
    if hist.MODEL.exists():
        raise ValueError("History model already frozen")
    arrays = [samples(name) for name in SOURCES]
    x, y = [np.concatenate(values) for values in list(zip(*arrays))[:2]]
    groups = np.repeat(np.arange(len(arrays)), [len(a) for a, _, _ in arrays])
    models, parameters = {}, {}
    for name in ("static", "history", "early"):
        # Early excludes the two studies with gradual curved slowdowns.
        mask = groups < len(SOURCES) - (2 if name == "early" else 0)
        bounds = ctx.BOUNDARIES if name == "static" else hist.BOUNDARIES
        data = x[mask, : bounds[-1]]
        params = ctx.optimize(data, y[mask], groups[mask], boundaries=bounds)
        models[name] = ctx.fit(data, y[mask], params, boundaries=bounds)
        parameters[name] = [
            dict(zip((*hist.FIELDS[: len(bounds) - 1], "ridge", "gain"), row.tolist(), strict=True))
            for row in np.exp(params)
        ]
        print(name, len(data), np.round(np.exp(params), 2), flush=True)
    meta = dict(
        context=digest(ctx.MODEL),
        sources={k: v[2] for k, v in zip(SOURCES, arrays, strict=True)},
        parameters=parameters,
        train=digest(Path(__file__)),
    )
    hist.OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.save(dict(meta=meta, models=models), hist.MODEL)
    save_json(hist.OUTPUT / "training.json", dict(**meta, model=digest(hist.MODEL)))


if __name__ == "__main__":
    torch.set_num_threads(3)
    run()
