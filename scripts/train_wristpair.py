"""Refit the history model with matched numbers of original and opposite wrist examples."""

from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_consensus import assemble, banks
from measure_palm_anatomy import digest, fresh
from measure_restart import bounded, estimator
from measure_temporal_palm import clip_inputs
from palm_coast import coast
import palm_context as ctx
import palm_history as hist
from palm_residual import error
from report_pause import load
import train_palm_history as training
from train_joint_grip import image, read

EXTRA = Path("runs/blender-palm-counterturn")
EXTRA_CONFIG = Path("configs/blender-palm-counterturn.json")
OUTPUT = Path("runs/blender-palm-wristpair")
CONFIG = Path("configs/blender-palm-wristpair.json")
MODEL = OUTPUT / "paired.pt"


def verify_pair(a, b):
    if (
        len(a) != len(b)
        or len(a) < 4
        or any(x != (-y if i == 3 else y) for i, (x, y) in enumerate(zip(a, b)))
    ):
        raise ValueError("Expected only the wrist parameter to change sign")


def verify_motion(a, b, i, j):
    for k in ("profiles", "views", "phases", "designs"):
        if a[k] != b[k]:
            raise ValueError("Changed rig or capture settings")
    if a["timing"][i] != b["timing"][j]:
        raise ValueError("Changed timing")
    for p, q in zip(a["motions"][i], b["motions"][j], strict=True):
        verify_pair(p, q)
    if i in a["controls"] or j in b["controls"]:
        verify_pair(a["controls"][i], b["controls"][j])


@torch.inference_mode()
def additional():
    """Recover capped poses from the first study and compute the opposite wrist poses."""
    cfg = read(hist.CONFIG)
    extra = read(EXTRA_CONFIG)
    for k in extra["motions"]:
        verify_motion(cfg, extra, k, k)
    old = fresh(cfg, hist.OUTPUT)
    new = assemble(EXTRA, EXTRA_CONFIG)
    test, saved, _ = load(hist.OUTPUT)
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    estimate, _ = estimator(hashes, {})
    examples = []
    for data, output in ((old, hist.OUTPUT), (new, EXTRA)):
        truth = {r["folder"]: r["parts"][0] for r, _ in data[-1]}
        samples = {}
        for reference, paths, grip, axis, clips, entries in clip_inputs(
            data, output / "fresh-test", "flat" if output == EXTRA else "studio"
        ):
            images = [image(p) for p in paths]
            if output == EXTRA:
                direct, risk = estimate(reference, paths, grip, axis, images, clips)
            for sl in clips:
                keys = [frame[0][0] for frame in entries[sl]]
                if output == EXTRA:
                    base = bounded(direct[sl], images[sl])
                    poses = coast(direct[sl], base, images[sl], risk[sl], [slice(None)], cap=True)
                else:
                    poses = np.stack([saved["records"][k]["poses"]["cap"] for k in keys])
                features = hist.describe(poses, images[sl], grip, axis)
                for k, x, p in zip(keys, features, poses, strict=True):
                    samples[k] = (x, error(p, truth[k], data[1]))
        examples.append(samples)
    original, flipped = examples
    if not flipped.keys() <= original.keys() or len(original) != 2 * len(flipped):
        raise ValueError("Unmatched wrist pairs")
    common = [original[k] for k in flipped]
    rest = [original[k] for k in original if k not in flipped]
    return dict(broad=common + rest, repeat=common + common, paired=common + list(flipped.values())), dict(
        predictions=test["prediction_sha256"],
        bend_manifest=digest(old[0] / "frames.json"),
        extra_manifest=digest(new[0] / "frames.json"),
        extra_config=extra,
        pairs=len(flipped),
    )


def run():
    if MODEL.exists():
        raise ValueError("Paired model already frozen")
    arrays = [training.samples(k) for k in training.SOURCES]
    if read(hist.OUTPUT / "training.json")["sources"] != {
        k: v[2] for k, v in zip(training.SOURCES, arrays, strict=True)
    }:
        raise ValueError("Changed history sources")
    extra, source = additional()
    models, parameters = {}, {}
    for name, pairs in extra.items():
        new_x, new_y = map(np.stack, zip(*pairs))
        x = np.concatenate([a[0] for a in arrays] + [new_x])
        y = np.concatenate([a[1] for a in arrays] + [new_y])
        # Both members of a pair always belong to the same study holdout.
        labels = np.repeat(np.arange(len(arrays) + 1), [len(a[0]) for a in arrays] + [len(pairs)])
        params = ctx.optimize(x, y, labels, boundaries=hist.BOUNDARIES)
        models[name] = ctx.fit(x, y, params, boundaries=hist.BOUNDARIES)
        parameters[name] = np.exp(params).tolist()
        print(name, len(x), flush=True)
    meta = dict(
        history=digest(hist.MODEL),
        context=digest(ctx.MODEL),
        source=source,
        parameters=parameters,
        samples=len(x),
        train=digest(Path(__file__)),
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.save(dict(meta=meta, models=models), MODEL)
    save_json(OUTPUT / "training.json", dict(**meta, model=digest(MODEL)))


def load_models(hashes):
    record = read(OUTPUT / "training.json")
    hashes[str(MODEL)] = digest(MODEL)
    if hashes[str(MODEL)] != record.pop("model") or record["context"] != digest(ctx.MODEL):
        raise ValueError("Changed paired checkpoint")
    state = torch.load(MODEL, map_location="cpu", weights_only=True)
    if state["meta"] != record:
        raise ValueError("Inconsistent paired data")
    return state["models"]


if __name__ == "__main__":
    torch.set_num_threads(3)
    run()
