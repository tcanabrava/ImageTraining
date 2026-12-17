"""Fit the grip alternatives on frozen lookahead poses, withholding one arm path at a time."""

from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_palm_anatomy import digest, fresh
from measure_temporal_palm import clip_inputs
import palm_lookahead as look
import palm_gripgate as gate
from report_pause import load
from train_joint_grip import image, read


def oracle(f, b, target):
    """Distance to the segment of all convex blends, using labels for diagnosis only."""
    gap = b - f
    along = ((target - f) * gap).sum(1) / np.maximum((gap * gap).sum(1), 1e-16)
    return np.linalg.norm(f + np.clip(along, 0, 1)[:, None] * gap - target, axis=1)


def samples():
    test, saved, _ = load(look.OUTPUT)
    if saved["policy"]["model"] != digest(look.MODEL):
        raise ValueError("Changed lookahead predictor")
    data = fresh(read(look.CONFIG), look.OUTPUT)
    truth = {r["folder"]: r for r, _ in data[-1]}
    records = saved["records"]
    keys, blocks = [], []
    for _, paths, grip, axis, clips, entries in clip_inputs(data, look.OUTPUT / "fresh-test", "studio"):
        for sl in clips:
            ids = [items[0][0] for items in entries[sl]]
            poses = [
                np.stack([records[k]["poses"][m] for k in ids]) for m in ("paired", "backward", "lookahead")
            ]
            risk = [records[k]["review_score"] for k in ids]
            blocks.append(gate.describe(*poses, [image(p) for p in paths[sl]], risk, grip, axis))
            keys.extend(ids)
    inputs = tuple(np.concatenate(x) for x in zip(*blocks))
    target = np.array([truth[k]["parts"][0]["origin"][:2] for k in keys]) / data[1]
    paths = np.array([truth[k]["clip"][:-2] for k in keys])
    hidden = read(look.OUTPUT / "hidden/predictions.json")["records"]
    mask = np.array([k in hidden for k in keys])
    meta = dict(
        predictions=test["prediction_sha256"],
        manifest=digest(data[0] / "frames.json"),
        frames=len(keys),
        fusion=digest(look.MODEL),
        train=digest(Path(__file__)),
        implementation=digest(Path(gate.__file__)),
    )
    return inputs, target, paths, mask, meta


def run():
    if gate.MODEL.exists():
        raise ValueError("Position models already frozen")
    inputs, target, paths, hidden, meta = samples()
    validation = {}
    for path in np.unique(paths):
        test = paths == path
        models = gate.train(tuple(x[~test] for x in inputs), target[~test])
        predictions = gate.positions(models, tuple(x[test] for x in inputs))
        errors = {k: np.linalg.norm(v - target[test], axis=1) for k, v in predictions.items()}
        errors["oracle"] = oracle(*inputs[2][test].transpose(1, 0, 2), target[test])
        validation[str(path)] = {
            k: dict(all=float(v.mean() * 576), hidden=float(v[hidden[test]].mean() * 576))
            for k, v in errors.items()
        }
    models = gate.train(inputs, target)
    meta.update(held_out=validation)
    gate.OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.save(dict(meta=meta, models=models), gate.MODEL)
    save_json(gate.OUTPUT / "training.json", dict(**meta, model=digest(gate.MODEL)))
    print(validation)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
