"""Fit palm residuals on saved predictions, then evaluate on a new set of clips."""

import argparse
from pathlib import Path

import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_palm_anatomy import fresh, digest
from measure_temporal_palm import clip_inputs, scale_marks
import palm_consensus as pc
import palm_residual as residual
import train_joint_grip as joint

SOURCES = (
    ("temporal", pc.OUTPUT / "development"),
    ("arm", pc.OUTPUT / "confirmation"),
    ("consensus", pc.OUTPUT / "fresh-test"),
    ("routing", pc.ROUTING_OUTPUT / "fresh-test"),
)
METHODS = ("joint", "routed", "position", "turn", "residual")


def samples(name, folder, *, features=residual.features):
    config = joint.read(Path(f"configs/blender-palm-{name}.json"))
    root, size, _, pairs = fresh(config, Path(f"runs/blender-palm-{name}"))
    path = folder / "predictions.json"
    if digest(path) != joint.read(folder / "comparison.json")["prediction_sha256"]:
        raise ValueError(f"Stale {name} predictions")
    saved = joint.read(path)["records"]
    x, y = [], []
    for row, ref in pairs:
        # The two layers share the same body, pose, and normalized errors.
        if row["name"] != config["designs"][0]:
            continue
        p = saved[row["folder"]]["poses"]["joint"]
        source = ref["parts"][0]
        body = joint.image(joint.base_path(root, row))
        x.append(features(p, source["origin"][:2], source["axes"][0][:2], body))
        y.append(residual.error(p, row["parts"][0], size))
    print(name, len(x), flush=True)
    return np.stack(x), np.stack(y), dict(predictions=digest(path), manifest=digest(root / "frames.json"))


def errors(y):
    return dict(
        grip_px=float(np.linalg.norm(y[:, :2], axis=1).mean() * 576),
        degrees=float(np.abs(np.degrees(y[:, 2])).mean()),
        absolute_log_length=float(np.abs(y[:, 3]).mean()),
    )


def develop():
    if residual.MODEL.exists():
        raise ValueError("Correction already frozen")
    xs, ys, sources, replay = [], [], {}, {}
    for name, folder in SOURCES:
        x, y, sources[name] = samples(name, folder)
        if len(xs) >= 2:
            report = dict(joint=errors(y))
            for key, width in (("marks_only", 11), ("silhouettes", x.shape[1])):
                model = residual.train(np.concatenate(xs)[:, :width], np.concatenate(ys))
                report[key] = errors(y - residual.predict(model, x[:, :width]))
            replay[name] = report
            print(name, report, flush=True)
        xs.append(x)
        ys.append(y)
    state = residual.train(np.concatenate(xs), np.concatenate(ys))
    meta = dict(
        sources=sources,
        replay=replay,
        samples=len(state["examples"]),
        gain=residual.GAIN,
        ridge=residual.RIDGE,
        config=joint.read(residual.CONFIG),
        selection=digest(pc.OUTPUT / "selection.json"),
    )
    residual.OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(**state, meta=meta), residual.MODEL)
    save_json(residual.OUTPUT / "training.json", dict(**meta, model=digest(residual.MODEL)))
    print("Frozen", digest(residual.MODEL), flush=True)


def confirm():
    extra = {}
    model = residual.load(extra)
    if model["meta"]["config"] != joint.read(residual.CONFIG):
        raise ValueError("Changed test protocol")

    def variants(blended, images, grip, axis):
        changes = residual.corrections(model, blended, images, grip, axis)
        yield "routed", blended
        for key in ("position", "turn", "residual"):
            yield key, residual.correct(
                blended, changes, images[0].width, turn=key != "position", stretch=key == "residual"
            )

    evaluate(residual.OUTPUT, residual.CONFIG, METHODS, model["meta"], extra, variants)


def evaluate(output, config, methods, meta, extra, variants, *, temporal=None):
    """Run the same frozen blend, forecast and layer renderer for each correction method."""
    import measure_consensus as study
    from arm_fit import proposals

    policy, reviewer, models = pc.load_policy()
    hashes = {str(study.banks.BASELINE): digest(study.banks.BASELINE)}
    data = study.assemble(output, config)
    dest = output / "fresh-test"
    records = {}
    for reference, paths, grip, axis, slices, entries in clip_inputs(data, dest, "flat"):
        poses, _, _ = proposals(reference, paths, grip, axis, slices, policy["ratio"], hashes)
        images = [joint.image(path) for path in paths]
        p, x = pc.evidence(poses, images, axis, slices)
        risk = pc.review_scores(x, reviewer)
        base = poses[study.BASELINE]
        arc = pc.continue_arc(base, p, data[1], slices)
        blended = pc.predict(p, x, models)["joint"]
        estimates = {"joint": blended} if "joint" in methods else {}
        direct = dict(variants(blended, images, grip, axis))
        for key, adjusted in direct.items():
            estimates[key] = pc.route_poses(base, arc, adjusted)
        if temporal is not None:
            estimates = temporal(estimates, direct, images, slices)
        if tuple(estimates) != methods:
            raise ValueError("Unexpected correction methods")
        for i, frame in enumerate(entries):
            shared = {k: v[i].tolist() for k, v in estimates.items()}
            for folder, part in frame:
                records[folder] = dict(
                    poses=scale_marks(part, axis, grip, shared),
                    arc_applied=bool(np.any(arc[i] != base[i])),
                    review_score=float(risk[i]),
                    review=bool(risk[i] >= reviewer["threshold"]),
                )
        print(reference, len(records), flush=True)
    if hashes != policy["hashes"]:
        raise ValueError("Changed consensus checkpoints")
    study.score(data, dest, dest, records, dict(**meta, hashes=hashes | extra), methods=methods)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "confirm"))
    args = parser.parse_args()
    if args.stage == "develop":
        develop()
    else:
        confirm()
