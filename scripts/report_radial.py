"""Audit grip-only ablations, paired exits and angular evidence after freezing predictions."""

from pathlib import Path

import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_consensus import metrics, score
from measure_context import SOURCES
from measure_palm_anatomy import digest, fresh
import measure_radial as trial
from measure_temporal_palm import clip_inputs
import palm_gripgate as gate
import palm_lookahead as look
import palm_radial as radial
import palm_residual as ridge
from report_gripgate import paired_frames, rig_pose, substitute
from report_lookahead import compare
from report_pause import load
from report_residual import audit_inputs
import train_palm_history as history
from train_palm_gripgate import oracle
import train_palm_radial as training
from train_joint_grip import image, read


def forearm(rows):
    # blender-anatomy.json orders landmarks as shoulder, elbow, wrist, fingers.
    poses = np.stack([np.asarray(row["landmarks"][2]) - row["landmarks"][1] for row in rows])
    return radial.basis(np.column_stack((np.zeros_like(poses), poses)))


def diagnostic_model():
    data = fresh(read(look.CONFIG), look.OUTPUT)
    rows = {r["folder"]: r for r, _ in data[-1]}
    ordered = [
        rows[frame[0][0]]
        for *_, entries in clip_inputs(data, look.OUTPUT / "fresh-test", "studio")
        for frame in entries
    ]
    inputs, target, *_ = training.samples()
    np.testing.assert_allclose(target * data[1], np.stack([r["parts"][0]["origin"][:2] for r in ordered]))
    return ridge.train(inputs["geometry"], radial.project(target - inputs["base"], forearm(ordered)))


def diagnostic(data, dest, model):
    """Use true forearm direction only for a separate, label-dependent grip diagnostic."""
    truth = {r["folder"]: r for r, _ in data[-1]}
    tracks = read(dest / "tracks.json")["records"]
    stats = {}
    for _, paths, grip, axis, clips, entries in clip_inputs(data, dest, "studio"):
        for sl in clips:
            keys = [frame[0][0] for frame in entries[sl]]
            images = [image(dest / "flat" / p.relative_to(data[0])) for p in paths[sl]]
            x = training.features(tracks, keys, images, grip, axis)
            delta = ridge.predict(model, x["geometry"])
            arm = forearm([truth[k] for k in keys])
            xy = data[1] * (x["base"] + radial.project(delta, arm.transpose(0, 2, 1)))
            f, b = [np.stack([tracks[k][m][:2] for k in keys]) for m in ("paired", "backward")]
            target = np.stack([truth[k]["parts"][0]["origin"][:2] for k in keys])
            best = oracle(f, b, target)
            for t, k in enumerate(keys):
                landmarks = np.asarray(truth[k]["landmarks"])
                stats[k] = dict(
                    projected_forearm_px=float(np.linalg.norm(landmarks[2] - landmarks[1])),
                    candidates_apart_px=float(np.linalg.norm(f[t] - b[t])),
                    best_blend_px=float(best[t]),
                    lookahead_px=float(np.linalg.norm(x["base"][t] * data[1] - target[t])),
                    x_bias_px=float(x["base"][t, 0] * data[1] - target[t, 0]),
                    uniform_near=bool(np.max(np.abs(x["near"][t])) < 1e-10),
                    uniform_wide=bool(np.max(np.abs(x["wide"][t])) < 1e-10),
                    forearm_grip_px=float(np.linalg.norm(xy[t] - truth[k]["parts"][0]["origin"][:2])),
                )
    return stats


def drift(stats):
    """Track shared error through each turn, averaging both exits and all profiles."""
    groups = {}
    for key, record in stats.items():
        _, view, pose, _ = key.split("/")
        motion, phase = pose.rsplit("-", 1)
        path = motion.removesuffix("reverse").removesuffix("continue")
        groups.setdefault(f"{view}/{path}", {}).setdefault(phase, []).append(record)
    return {
        group: {
            phase: {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k.endswith("_px")}
            for phase, rows in phases.items()
        }
        for group, phases in groups.items()
    }


def summarize(rows, stats, paired=False):
    selected = [stats[r["folder"]] for r in rows if r["folder"] in stats]
    if len(selected) * 2 != len(rows):
        raise ValueError("Missing designs")
    result = dict(
        layers=len(rows),
        scores=metrics(rows, radial.METHODS),
        diagnostic=dict(
            frames=len(selected),
            best_blend_px=float(np.mean([s["best_blend_px"] for s in selected])),
            candidates_apart_px=float(np.mean([s["candidates_apart_px"] for s in selected])),
            uniform_near=sum(s["uniform_near"] for s in selected),
            uniform_wide=sum(s["uniform_wide"] for s in selected),
            forearm_grip_px=float(np.mean([s["forearm_grip_px"] for s in selected])),
        ),
    )
    if paired:
        result["vs_geometry"] = {m: compare(rows, "geometry", m) for m in radial.METHODS if m != "geometry"}
    return result


def compensation(data, dest, keys, records, scores, rows):
    """Re-render the two grips with identical, label-derived direction or complete basis."""
    picked = [(r, ref) for r, ref in data[-1] if r["folder"] in keys]
    corrected = {}
    for r, ref in picked:
        key = r["folder"]
        target = r["parts"][0]
        basis = rig_pose(ref["parts"][0], target)[2:]
        poses = {}
        for m in ("geometry", "wide"):
            p = records[key]["poses"][m]
            poses[m + "_angle"] = substitute(p, target)["true_angle"]
            poses[m + "_basis"] = [*p[:2], *basis]
        corrected[key] = dict(poses=poses)
    folder = dest / "diagnostic"
    folder.mkdir(exist_ok=True)
    control = score(
        (*data[:-1], picked),
        dest,
        folder,
        corrected,
        dict(diagnostic=True, source=scores["prediction_sha256"], script=digest(Path(__file__))),
        methods=tuple(next(iter(corrected.values()))["poses"]),
    )
    original = {r["folder"]: r for r in rows}
    # Count layers where changing only direction reverses an overlap loss.
    lost = [
        r
        for r in control
        if original[r["folder"]]["wide"]["grip_px"] < original[r["folder"]]["geometry"]["grip_px"]
        and original[r["folder"]]["wide"]["visible"] < original[r["folder"]]["geometry"]["visible"]
    ]
    return dict(
        control=read(folder / "comparison.json"),
        closer_grip_lower_iou=len(lost),
        reversed_by_angle=sum(r["wide_angle"]["visible"] > r["geometry_angle"]["visible"] for r in lost),
        reversed_by_basis=sum(r["wide_basis"]["visible"] > r["geometry_basis"]["visible"] for r in lost),
    )


def report(replay, model):
    study = gate if replay else radial
    dest = radial.OUTPUT / ("replay" if replay else "fresh-test")
    cfg = read(study.CONFIG)
    data = fresh(cfg, study.OUTPUT)
    scores = read(dest / "comparison.json")
    frozen = read(dest / "predictions.json")
    rows = read(dest / "frames.json")
    records = frozen["records"]
    policy = trial.protocol() | dict(
        config=cfg,
        manifest=digest(data[0] / "frames.json"),
        tracks=digest(dest / "tracks.json"),
        trial=digest(Path(trial.__file__)),
        training=digest(radial.MODEL),
    )
    if (
        any(frozen["policy"][k] != v for k, v in policy.items())
        or digest(dest / "predictions.json") != scores["prediction_sha256"]
        or digest(dest / "frames.json") != scores["frames_sha256"]
        or metrics(rows, radial.METHODS) != scores["scores"]
        or sorted(records) != sorted(r["folder"] for r, _ in data[-1])
        or sorted(records) != sorted(r["folder"] for r in rows)
    ):
        raise ValueError("Changed inputs or scores")
    for item in records.values():
        poses = item["poses"]
        if any(poses[m][2:] != poses["lookahead"][2:] for m in radial.METHODS):
            raise ValueError("Grip experiment changed the transform basis")
    if replay:
        original = {r["folder"]: r for r in load(gate.OUTPUT)[2]}
        if any(
            row[m]["visible"] != original[row["folder"]][m]["visible"]
            for row in rows
            for m in ("geometry", "lookahead")
        ):
            raise ValueError("Previous IoU changed")
    exits, keys = paired_frames(data, cfg)
    groups = {"all": rows}
    for label, ids in keys.items():
        groups[label] = [r for r in rows if r["folder"] in ids]
    for label in ("all", "hidden"):
        for view in cfg["views"]:
            groups[label + "_" + view] = [r for r in groups[label] if r["view"] == view]
        for name in cfg["motions"]:
            if name.endswith("reverse"):
                arm = name.removesuffix("reverse")
                groups[label + "_" + arm] = [r for r in groups[label] if r["motion"].startswith(arm)]
    stats = diagnostic(data, dest, model)
    return dict(
        policy=frozen["policy"],
        scores=scores,
        exits=exits,
        drift=drift(stats),
        compensation=compensation(data, dest, keys["hidden"], records, scores, rows),
        groups={k: summarize(v, stats, k in ("all", "hidden")) for k, v in groups.items() if v},
    )


def run():
    train = read(radial.OUTPUT / "training.json")
    if train["model"] != digest(radial.MODEL) or any(train[k] != v for k, v in training.protocol().items()):
        raise ValueError("Changed training protocol")
    model = diagnostic_model()
    sources = (
        *SOURCES,
        ("context", None),
        *((s, None) for s in (*history.SOURCES, "bend", "counterturn", "wristpair", "lookahead", "gripgate")),
    )
    result = dict(
        training=train,
        report=digest(Path(__file__)),
        replay=report(True, model),
        fresh=report(False, model),
        alpha=audit_inputs(sources, radial.OUTPUT),
    )
    save_json(Path("docs/benchmarks/blender-palm-radial.json"), result)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
