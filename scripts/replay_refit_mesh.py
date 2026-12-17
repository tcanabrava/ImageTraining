"""Revisit the exact three-body mesh comparison with frozen, body-only refits."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from probe_joint_refit import digest, read, solve, tracks

PREVIOUS = Path("docs/benchmarks/blender-remesh-visible.json")
METHODS = ("shoulder", "bridge", "joint", "steady")


def estimate(name, clip, folder):
    original = solve(name, clip, folder, False)
    followup = solve(name, clip, folder, True, steady=True)
    original["guides"].update(followup["guides"])
    return original


def measure(task, scale, shape):
    from score_joint_refit import banks, score
    from probe_remesh import correct, depth, pilot, record, variants

    root, folder, row, saved, clip, frames = task
    ref = dict(axes=depth.basis(saved["neutral"]), grip=saved["origin"])
    alpha = banks.image(root / row["folder"] / "unoccluded.png").getchannel("A")
    box = alpha.point(lambda x: 255 if x >= 128 else 0).getbbox()
    faces = np.array(shape["faces"], np.int32)
    camera = np.array(shape["vertices"]) @ record(row, scale)["axes"]
    raw = camera[:, [2, 0, 1]] * [-1, 1, -1]
    initial = pilot.register((raw - raw.mean(0)) / np.ptp(raw, axis=0).max(), ref, box)
    aligned = variants(initial, faces, ref, np.array(alpha))["aligned"]
    corrected = correct(initial, aligned, faces, ref, np.array(alpha))["metric"]
    mesh = saved | dict(solid=dict(vertices=corrected, faces=faces))
    rebuilt = score((root, folder, row, mesh, clip, frames))
    return score(task), rebuilt


def summarize(rows, baseline, key):
    from score_joint_refit import stats, paired

    if len(rows) != baseline["n"] or len({r["folder"] for r in rows}) != len(rows):
        raise ValueError("Changed layer count or duplicates")
    result = stats(rows, METHODS)
    for k in ("visible", "misses", "below_10"):
        if abs(result["scores"]["shoulder"][k] - baseline[k][key]) > 1e-12:
            raise ValueError(f"{key} baseline changed for {k}")
    failed = [r for r in rows if r["shoulder"]["visible"] == 0]
    if {r["folder"] for r in failed} != {r["folder"] for r in rows if r["inside"]}:
        raise ValueError("Original misses differ from bridged frames")
    result.update(
        failed=stats(failed, METHODS),
        outside=stats([r for r in rows if not r["inside"]], METHODS),
        versus_shoulder={m: paired(rows, "shoulder", m) for m in METHODS[1:]},
        versus_bridge={m: paired(rows, "bridge", m) for m in METHODS[2:]},
    )
    return result


def run():
    base, folder, paths = tracks("shoulder")
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        jobs = {
            k: pool.submit(estimate, k, v, folder) for k, v in base.items() if not k.startswith("fresh-3/")
        }
        clips = {k: j.result() for k, j in jobs.items()}
    prediction = sha256(json.dumps(clips, sort_keys=True, allow_nan=False).encode()).hexdigest()
    print("Frozen", prediction, flush=True)
    from probe_remesh import rebuild
    from score_joint_refit import banks, study_data

    previous = read(PREVIOUS)
    if any(digest(Path(p)) != v for p, v in previous["hashes"].items()):
        raise ValueError("Previous mesh study changed")
    hashes = {
        str(p): digest(p)
        for p in [
            *paths,
            PREVIOUS,
            banks.BASELINE,
            *[
                Path("scripts") / s
                for s in (
                    "replay_refit_mesh.py",
                    "joint_refit.py",
                    "probe_joint_refit.py",
                    "score_joint_refit.py",
                )
            ],
        ]
    }
    shapes = rebuild()
    jobs = []
    with ProcessPoolExecutor(
        max_workers=4, mp_context=get_context("spawn"), initializer=banks.initialize
    ) as pool:
        expected = {}
        for study in ("designs", "shoulder"):
            # study_data also indexes the fourth body, which belongs to a different study.
            tasks, controls = study_data(study, base | clips, hashes)
            for method, records in controls.items():
                expected.setdefault(method, {}).update(records)
            manifest = read(tasks[0][0] / "frames.json")
            scale = manifest["size"] / manifest["ortho_scale"]
            for task in tasks:
                row = task[2]
                if row["body"] != "fresh-3":
                    jobs.append(pool.submit(measure, task, scale, shapes[row["name"]]))
        results = [job.result() for job in jobs]
    report = dict(hashes=hashes, predictions=prediction)
    for i, key in enumerate(("parametric", "metric")):
        rows = [r for group in results for r in group[i]]
        if key == "parametric":
            for row in rows:
                for method, records in expected.items():
                    if row[method]["visible"] != records[row["folder"]]["visible"]:
                        raise ValueError(f"{method} control changed for {row['folder']}")
        report[key] = summarize(rows, previous["all"], key)
        print(key, report[key]["scores"], flush=True)
    Path("docs/benchmarks/blender-remesh-refit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
