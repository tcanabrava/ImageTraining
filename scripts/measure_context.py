"""Learn pose similarity on previous studies, then compare frozen corrections on fresh clips."""

import argparse
from pathlib import Path

import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_residual as study
from measure_palm_anatomy import digest, fresh
import palm_consensus as pc
import palm_context as ctx
import palm_residual as prior
from train_joint_grip import read
from refine_palm import projected_shape, WIDTH

SOURCES = (*study.SOURCES, ("residual", prior.OUTPUT / "fresh-test"))
METHODS = ("residual", "refit", "shared", "original_crops", "context", "shape")


def develop():
    if ctx.MODEL.exists():
        raise ValueError("Context model already frozen")
    xs, ys, sources = [], [], {}
    for name, folder in SOURCES:
        x, y, sources[name] = study.samples(name, folder, features=ctx.features)
        xs.append(x)
        ys.append(y)
    x, y = np.concatenate(xs), np.concatenate(ys)
    labels = np.repeat(np.arange(len(xs)), [len(v) for v in xs])
    examples = torch.from_numpy(x)
    models, parameters = {}, {}
    for method in ("shared", "original_crops", "context"):
        data = x
        if method == "original_crops":
            data = x.copy()
            data[:, 731:] = 0
        params = ctx.optimize(data, y, labels, shared=method == "shared")
        # For this control, omit the extra two image crops in both training and inference.
        if method == "original_crops":
            params[:, 8:10] = -np.inf
        models[method] = ctx.fit(x, y, params)["heads"]
        parameters[method] = [
            dict(zip((*ctx.FIELDS, "ridge", "gain"), row.tolist(), strict=True)) for row in np.exp(params)
        ]
        print(method, parameters[method], flush=True)
    state = prior.train(x[:, :731], y)
    meta = dict(
        sources=sources,
        samples=len(x),
        config=read(ctx.CONFIG),
        selection=digest(pc.OUTPUT / "selection.json"),
        parameters=parameters,
        heads=list(ctx.HEADS),
        refit_gain=prior.GAIN,
        refit_ridge=prior.RIDGE,
    )
    ctx.OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.save(
        dict(
            meta=meta,
            examples=examples,
            heads=models["context"],
            shared=models["shared"],
            original_crops=models["original_crops"],
            refit=state["coefficients"],
        ),
        ctx.MODEL,
    )
    save_json(ctx.OUTPUT / "training.json", dict(**meta, model=digest(ctx.MODEL)))
    print("Frozen", digest(ctx.MODEL), flush=True)


def shape_labels(meta):
    """Relative shear and signed width for the two-mark renderer. Training labels only."""
    labels = []
    for name, folder in SOURCES:
        cfg = read(Path(f"configs/blender-palm-{name}.json"))
        root, size, scale, pairs = fresh(cfg, Path(f"runs/blender-palm-{name}"))
        if meta["sources"][name] != dict(
            predictions=digest(folder / "predictions.json"), manifest=digest(root / "frames.json")
        ):
            raise ValueError(f"Changed {name} training examples")
        saved = read(folder / "predictions.json")["records"]

        def projection(row):
            axes = np.array(row["parts"][0]["axes"], dtype=float)
            axes[:, 2] *= size / scale
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            return projected_shape(axes, 100, WIDTH, 0.21 * WIDTH)

        for row, ref in pairs:
            if row["name"] != cfg["designs"][0]:
                continue
            l0, s0, w0 = projection(ref)
            length, shear, width = projection(row)
            target = WIDTH * np.array([shear - length / l0 * s0, width]) / w0
            labels.append(target - saved[row["folder"]]["poses"]["joint"][4:])
    return np.stack(labels)


def confirm():
    hashes = {}
    model = ctx.load(hashes)
    baseline = prior.load(hashes)
    meta = model["meta"]
    if (
        meta["config"] != read(ctx.CONFIG)
        or meta["refit_gain"] != prior.GAIN
        or meta["refit_ridge"] != prior.RIDGE
    ):
        raise ValueError("Changed comparison protocol")
    refit = dict(examples=model["examples"][:, :731], coefficients=model["refit"])
    # Secondary offline control. Reuse the fixed kernel from the matched-data refit.
    shape = prior.train(refit["examples"], shape_labels(meta))

    def variants(blended, images, grip, axis):
        x = ctx.describe(blended, images, grip, axis)
        for key in ("residual", "refit", "shared", "original_crops"):
            if key in ("residual", "refit"):
                changes = prior.predict(baseline if key == "residual" else refit, x[:, :731])
            else:
                correction = dict(examples=model["examples"], heads=model[key])
                changes = ctx.predict(correction, x)
            yield key, prior.correct(blended, changes, images[0].width)
        adjusted = prior.correct(blended, ctx.predict(model, x), images[0].width)
        yield "context", adjusted
        shaped = adjusted.copy()
        shaped[:, 4:] += prior.predict(shape, x[:, :731])
        yield "shape", shaped

    study.evaluate(ctx.OUTPUT, ctx.CONFIG, METHODS, meta, hashes, variants)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "confirm"))
    args = parser.parse_args()
    if args.stage == "develop":
        develop()
    else:
        confirm()
