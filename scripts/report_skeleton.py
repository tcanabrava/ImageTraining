"""Audit the two frozen silhouette experiments, including the independent Blender playback."""

from pathlib import Path
import numpy as np
from equipment_fitter.data import save_json
import measure_skeleton as trial
from measure_consensus import metrics
from measure_palm_anatomy import fresh
from report_gripgate import paired_frames
from report_lookahead import compare
from report_pause import load
from skeleton_fit import Surface, Rig, transforms
from solve_skeleton import ROOT, alpha, source, digest, protocol
from train_joint_grip import read

FITS = ("independent", "skeleton", "regularized")


def stats(values):
    a = np.asarray(values)
    return dict(
        mean=float(a.mean()), median=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max())
    )


def project_joints(surface, clip, method):
    rig = Rig(surface, (np.array(clip["shape"]) - 0.5) / 0.2, clip["camera"])
    tr = transforms(rig.points, clip["estimates"][method]["angles"])
    joints = (tr[:, 1:, :, :3] @ rig.points[-15:-5, :, None])[..., 0] + tr[:, 1:, :, 3]
    return joints @ rig.matrix.T + rig.offset


def playback(name, clip, method):
    folder = ROOT / ("playback" if method == "skeleton" else "regularized-playback") / name
    saved = read(folder / "joints.json")
    if saved["poses"] != clip["estimates"][method]["angles"]:
        raise ValueError(f"Stale animation for {name}")
    overlap = []
    for i in range(len(saved["poses"])):
        actual = alpha(folder / f"{i}.png") >= 128
        expected = alpha(source(False) / f"{name}-{i}/base.png") >= 128
        overlap.append((actual & expected).sum() / (actual | expected).sum())
    return np.asarray(saved["frames"]), overlap


def reconstruction(surface, cfg, data, clips, replay):
    truth = {
        r["folder"].rsplit("/", 1)[0]: r["landmarks"][:3] for r, _ in data[-1] if r["category"] == "sword"
    }
    errors = {method: [] for method in FITS}
    wrists = {method: [] for method in FITS}
    shapes, views = [], []
    body = {m: [] for m in FITS[1:]}
    played = {m: [] for m in FITS[1:]}
    for name, clip in clips.items():
        profile, view, motion = name.split("/")
        x, y, z = cfg["views"][view]
        views.append(
            clip["camera"][:3]
            - np.array([np.arctan2(x, -y), -np.arctan2(z - 1.01, np.hypot(x, y)), 576 / 2.64])
        )
        shapes.append(np.array(clip["shape"]) - cfg["profiles"][int(profile.split("-")[1])])
        target = np.array([truth[f"{name}-{i}"] for i in range(cfg["phases"])])
        for method in FITS:
            uv = project_joints(surface, clip, method)
            errors[method].extend(np.linalg.norm(uv[:, 1:4] - target, axis=2))
            angles = np.asarray(clip["estimates"][method]["angles"])
            wrists[method].extend(abs(np.rad2deg(angles[:, 3] - cfg["wrist"][motion])))
            if not replay and method in body:
                points, ious = playback(name, clip, method)
                body[method].extend(ious)
                played[method].extend(np.linalg.norm(points[:, 1:4] - target, axis=2))

    def joints(values):
        return dict(zip(("shoulder", "elbow", "wrist"), np.mean(values, axis=0).tolist(), strict=True))

    result = dict(
        arm_mae_px={k: joints(v) for k, v in errors.items()},
        roll_error_deg={k: stats(v) for k, v in wrists.items()},
        shape_mae=np.mean(np.abs(shapes), axis=0).tolist(),
        camera_mae=(np.mean(np.abs(views), axis=0) * [180 / np.pi, 180 / np.pi, 1]).tolist(),
    )
    if not replay:
        result["playback"] = {
            m: dict(frames=len(v), iou=stats(v), min_iou=float(min(v)), arm_mae_px=joints(played[m]))
            for m, v in body.items()
        }
        result["playback_script"] = digest(Path("scripts/replay_skeleton.py"))
    return result


def failed_poses(rows, clips, cfg, replay):
    """Compare fitted and scripted elbow angles only after scoring."""
    examples = {}
    for r in rows:
        if r["regularized"]["visible"] > 0:
            continue
        key = r["folder"].rsplit("/", 1)[0]
        if key in examples:
            examples[key]["missed"].append(r["category"])
            continue
        name, index = key.rsplit("-", 1)
        motion, i = r["motion"], int(index)
        clip = clips[name]
        a, b = np.array(cfg["motions"][motion])[:, 2]
        t = cfg["timing"][motion][i] if motion in cfg.get("timing", {}) else i / (cfg["phases"] - 1)
        elbow = (1 - t) * a + t * b
        if motion in cfg.get("controls", {}):
            elbow = (1 - t) ** 2 * a + 2 * t * (1 - t) * cfg["controls"][motion][2] + t * t * b
        example = dict(
            missed=[r["category"]],
            grip_px=r["regularized"]["grip_px"],
            direction_deg=r["regularized"]["degrees"],
            elbow_deg=float(elbow),
            fitted_elbow_deg=float(np.rad2deg(clip["estimates"]["regularized"]["angles"][i][2])),
        )
        if not replay:
            example["body_iou"] = float(playback(name, clip, "regularized")[1][i])
        examples[key] = example
    return examples


def audit(surface, replay):
    study = trial.palm_gripgate if replay else trial.palm_radial
    cfg = read(study.CONFIG)
    data = fresh(cfg, study.OUTPUT)
    base, _, original = load(study.OUTPUT)
    folder = ROOT / ("replay" if replay else "fresh-test")
    path = ROOT / ("replay-tracks.json" if replay else "tracks.json")
    tracks = read(path)
    saved, report, rows = (read(folder / f"{k}.json") for k in ("predictions", "comparison", "frames"))
    expected = dict(
        solver=protocol(),
        tracks=digest(path),
        test_manifest=digest(data[0] / "frames.json"),
        baseline=base["prediction_sha256"],
        trial=digest(Path(trial.__file__)),
    )
    if (
        saved["policy"] != expected
        or tracks["protocol"] != expected["solver"]
        or report["prediction_sha256"] != digest(folder / "predictions.json")
        or report["frames_sha256"] != digest(folder / "frames.json")
        or report["scores"] != metrics(rows, trial.METHODS)
        or sorted(saved["records"]) != sorted(r["folder"] for r in rows)
        or {r["folder"]: r["geometry"] for r in rows} != {r["folder"]: r["geometry"] for r in original}
    ):
        raise ValueError("Inconsistent frozen results")
    _, groups = paired_frames(data, cfg)
    for r in rows:
        path_name = r["motion"].removesuffix("reverse").removesuffix("continue")
        for group in (path_name, r["view"], r["category"]):
            groups.setdefault(group, set()).add(r["folder"])
    return dict(
        test=report,
        regularized_misses=failed_poses(rows, tracks["clips"], cfg, replay),
        policy=expected,
        reconstruction=reconstruction(surface, cfg, data, tracks["clips"], replay),
        angle_error_deg={m: stats([r[m]["degrees"] for r in rows]) for m in trial.METHODS},
        paired={
            f"{a}_to_{b}": compare(rows, a, b)
            for a, b in [
                *(("geometry", m) for m in trial.METHODS[1:]),
                ("independent", "skeleton"),
                ("skeleton", "regularized"),
            ]
        },
        groups={
            key: dict(
                layers=len(names), scores=metrics([r for r in rows if r["folder"] in names], trial.METHODS)
            )
            for key, names in groups.items()
            if names
        },
    )


if __name__ == "__main__":
    surface = Surface()
    save_json(
        Path("docs/benchmarks/blender-skeleton.json"),
        dict(radial=audit(surface, False), gripgate=audit(surface, True)),
    )
