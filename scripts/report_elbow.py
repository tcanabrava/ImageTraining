"""Recheck the sealed predictions, reconstruct elbow labels, and audit changed placements."""

import argparse
from pathlib import Path
import numpy as np
from equipment_fitter.data import save_json
import elbow_fit
from measure_consensus import metrics
import measure_elbow as trial
from report_lookahead import compare
from report_skeleton import stats
from solve_elbow import ROOT, STUDIES, inputs, protocol
from train_joint_grip import read
from solve_skeleton import digest

OUT = Path("docs/benchmarks/blender-elbow.json")


def target_bend(cfg, motion):
    a, b = np.asarray(cfg["motions"][motion])[:, 2]
    t = np.asarray(cfg.get("timing", {}).get(motion, np.linspace(0, 1, cfg["phases"])))
    if motion in cfg.get("controls", {}):
        return a * (1 - t) ** 2 + 2 * t * (1 - t) * cfg["controls"][motion][2] + b * t**2
    return a + (b - a) * t


def tracks(study):
    path, _ = inputs(study)
    base = read(path)["clips"]
    new = read(ROOT / f"{study}.json")
    if new["policy"] != protocol(study) or set(new["clips"]) != set(base):
        raise ValueError("Inconsistent frozen elbow tracks")
    return base, new["clips"]


def angles(cfg, base, clips):
    errors = {m: [] for m in trial.METHODS[1:]}
    rolls = {m: [] for m in errors}
    before = {m: [] for m in ("local", "path", "best_available")}
    selections = []
    for name, clip in clips.items():
        motion = name.split("/")[-1]
        truth = target_bend(cfg, motion)
        poses = np.asarray(clip["candidates"])
        costs = np.asarray(clip["costs"])
        old = np.array(base[name]["estimates"]["regularized"]["angles"])
        if not np.array_equal(old[:, :4], poses[:, 0]) or len(truth) != len(poses):
            raise ValueError("Original pose missing from candidates")
        local = costs.argmin(1)
        path = elbow_fit.select(poses, costs)
        if clip["choices"] != dict(local=local.tolist(), path=path.tolist()):
            raise ValueError("Stale path")
        selections.extend(path != local)
        gaps = abs(np.rad2deg(poses[:, :, 2]) - truth[:, None])
        before["best_available"].extend(gaps.min(1))
        for m, idx in (("local", local), ("path", path)):
            before[m].extend(gaps[np.arange(len(poses)), idx])
        fits = base[name]["estimates"] | clip["estimates"]
        for m in errors:
            q = np.array(fits[m]["angles"])
            if not np.array_equal(q[:, 4:], old[:, 4:]):
                raise ValueError("Non-arm control changed")
            errors[m].extend(abs(np.rad2deg(q[:, 2]) - truth))
            rolls[m].extend(abs(np.rad2deg(q[:, 3] - cfg["wrist"][motion])))
    return dict(
        frames=len(selections),
        changed_choices=int(sum(selections)),
        initial_elbow_deg={m: stats(values) for m, values in before.items()},
        fitted_elbow_deg={m: stats(values) for m, values in errors.items()},
        fitted_roll_deg={m: stats(values) for m, values in rolls.items()},
    )


def audit(study):
    folder = ROOT / study
    data = trial.dataset(study)
    cfg = read(data[0] / "frames.json")["config"]
    report = read(folder / "comparison.json")
    saved = read(folder / "predictions.json")
    rows = read(folder / "frames.json")
    expected = sorted(r["folder"] for r, _ in data[-1])
    if (
        digest(folder / "frames.json") != report["frames_sha256"]
        or digest(folder / "predictions.json") != report["prediction_sha256"]
        or saved["policy"] != trial.policy(study, data)
        or sorted(saved["records"]) != expected
        or sorted(r["folder"] for r in rows) != expected
        or report["scores"] != metrics(rows, trial.METHODS)
    ):
        raise ValueError("Changed benchmark")
    if study != "reserved":
        prior = trial.geometry(study).parent
        original = read(prior / "comparison.json")
        if original["prediction_sha256"] != saved["policy"]["geometry"] or any(
            original["scores"][m] != report["scores"][m] for m in trial.METHODS[:2]
        ):
            raise ValueError("Changed comparison baselines")
    base, clips = tracks(study)
    result = angles(cfg, base, clips)
    groups = {}
    misses = {}
    for row in rows:
        motion = row["motion"]
        path = motion.removesuffix("continue").removesuffix("reverse")
        for group in (path, row["view"], row["category"], row["body"]):
            groups.setdefault(group, []).append(row)
        if min(row[m]["visible"] for m in ("regularized", "path")) == 0:
            key = row["folder"]
            name, i = key.rsplit("/", 1)[0].rsplit("-", 1)
            fits = base[name]["estimates"] | clips[name]["estimates"]
            misses[key] = dict(
                target_elbow_deg=float(target_bend(cfg, motion)[int(i)]),
                fits={
                    m: dict(
                        elbow_deg=float(np.rad2deg(fits[m]["angles"][int(i)][2])),
                        grip_px=row[m]["grip_px"],
                        degrees=row[m]["degrees"],
                        visible=row[m]["visible"],
                    )
                    for m in trial.METHODS[1:]
                },
            )
    return dict(
        test=report,
        policy=saved["policy"],
        joints=result,
        misses=misses,
        pairs={
            f"{a}_to_{b}": compare(rows, a, b)
            for a, b in (
                ("geometry", "path"),
                ("regularized", "polish"),
                ("regularized", "local"),
                ("regularized", "path"),
                ("polish", "path"),
                ("local", "path"),
            )
        },
        groups={k: dict(layers=len(v), scores=metrics(v, trial.METHODS)) for k, v in groups.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES)
    study = parser.parse_args().study
    results = {s: audit(s) for s in ([study] if study else STUDIES)}
    save_json(ROOT / f"{study}-audit.json" if study else OUT, results)
    for name, result in results.items():
        print(name)
        for key, m in result["test"]["scores"].items():
            print(
                key,
                *(round(m[k], 5) for k in ("visible", "amodal", "grip_px", "degrees", "below_10", "zero")),
            )
        print(result["joints"])
