"""Fit on the earlier lookahead clips, withholding complete paths and views in turn."""

from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_palm_anatomy import digest, fresh
from measure_temporal_palm import clip_inputs
import palm_gripgate as gate
import palm_lookahead as look
import palm_radial as radial
import palm_residual as ridge
from report_pause import load
from train_joint_grip import image, read


def features(tracks, keys, images, grip, axis):
    poses = [np.stack([tracks[k][name] for k in keys]) for name in ("paired", "backward", "lookahead")]
    risk = [tracks[k]["review_score"] for k in keys]
    return radial.describe(*poses, images, risk, grip, axis)


def protocol():
    return dict(
        training=digest(Path(__file__)),
        implementation=digest(Path(radial.__file__)),
        baseline=digest(Path(gate.__file__)),
        ridge=digest(Path(ridge.__file__)),
        fusion=digest(look.MODEL),
        predictions=digest(look.OUTPUT / "fresh-test/predictions.json"),
        hidden=digest(look.OUTPUT / "hidden/predictions.json"),
        manifest=digest(look.OUTPUT / "fresh/frames.json"),
    )


def samples():
    _, saved, _ = load(look.OUTPUT)
    if saved["policy"]["model"] != digest(look.MODEL):
        raise ValueError("Unexpected lookahead model")
    data = fresh(read(look.CONFIG), look.OUTPUT)
    truth = {r["folder"]: r for r, _ in data[-1]}
    tracks = {k: dict(**v["poses"], review_score=v["review_score"]) for k, v in saved["records"].items()}
    keys, blocks = [], []
    for _, paths, grip, axis, clips, entries in clip_inputs(data, look.OUTPUT / "fresh-test", "studio"):
        for sl in clips:
            ids = [frame[0][0] for frame in entries[sl]]
            blocks.append(features(tracks, ids, [image(p) for p in paths[sl]], grip, axis))
            keys.extend(ids)
    inputs = {k: np.concatenate([block[k] for block in blocks]) for k in blocks[0]}
    target = np.array([truth[k]["parts"][0]["origin"][:2] for k in keys]) / data[1]
    groups = dict(
        path=np.array([truth[k]["clip"][:-2] for k in keys]),
        view=np.array([truth[k]["view"] for k in keys]),
    )
    hidden = read(look.OUTPUT / "hidden/predictions.json")["records"]
    return inputs, target, groups, np.array([k in hidden for k in keys]), data[1]


def validate(inputs, target, groups, hidden, size):
    results = {}
    for field, labels in groups.items():
        results[field] = {}
        for value in np.unique(labels):
            test = labels == value
            models = radial.train({k: x[~test] for k, x in inputs.items()}, target[~test])
            fits = radial.predict(models, {k: x[test] for k, x in inputs.items()})
            errors = {k: size * np.linalg.norm(p - target[test], axis=1) for k, p in fits.items()}
            rows = {}
            for name, mask in (("all", np.ones(test.sum(), bool)), ("hidden", hidden[test])):
                if mask.any():
                    rows[name] = dict(
                        frames=int(mask.sum()), grip_px={k: float(e[mask].mean()) for k, e in errors.items()}
                    )
                    print(
                        field,
                        value,
                        name,
                        mask.sum(),
                        {k: round(v, 3) for k, v in rows[name]["grip_px"].items()},
                    )
            results[field][str(value)] = rows
    return results


def run():
    if radial.MODEL.exists():
        raise ValueError("Models already frozen")
    inputs, target, groups, hidden, size = samples()
    validation = validate(inputs, target, groups, hidden, size)
    models = radial.train(inputs, target)
    baseline = gate.load({})["geometry"]
    for k in baseline:
        torch.testing.assert_close(models["geometry"][k], baseline[k], atol=1e-10, rtol=0)
    meta = dict(**protocol(), frames=len(target), held_out=validation)
    radial.OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.save(dict(meta=meta, models=models), radial.MODEL)
    save_json(radial.OUTPUT / "training.json", dict(**meta, model=digest(radial.MODEL)))


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
