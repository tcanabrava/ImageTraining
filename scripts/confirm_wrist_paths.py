"""Stress-test wrist paths on a new off-center turn and delayed reversal on tmpfs."""

from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import tempfile
import subprocess

from confirm_joint_refit import render, score_clips
import fit_elbow
from probe_wrist_paths import estimate, digest, surface
from probe_wrist import read, stamp
from wrist_paths import extend

CONFIG = Path("configs/blender-wrist-paths.json")


def predict(folder, name, n):
    ref = folder / Path(name).parent / "neutral/base.png"
    frames = [folder / f"{name}-{j}/base.png" for j in range(n)]
    base = estimate(fit_elbow.fit(ref, frames), name, folder)
    return extend(surface(), base, controls=True)


def trial(temp):
    config = read(CONFIG)
    paths = [
        CONFIG,
        *[
            Path(f"scripts/{k}.py")
            for k in (
                "confirm_wrist_paths",
                "wrist_paths",
                "probe_wrist_paths",
                "confirm_joint_refit",
                "joint_refit",
                "fit_elbow",
                "skeleton_fit",
                "score_joint_refit",
            )
        ],
    ]
    hashes = {str(p): digest(p) for p in paths}
    render(temp, CONFIG)
    print("Rendered", flush=True)
    root = temp / "fresh"
    names = [f"fresh-0/{v}/{m}" for v in config["views"] for m in config["motions"]]
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        jobs = {n: pool.submit(predict, root, n, config["phases"]) for n in names}
        clips = {n: j.result() for n, j in jobs.items()}
    prediction = stamp(clips)
    print("Frozen", prediction, flush=True)
    from score_joint_refit import stats, paired, banks

    rows = score_clips(temp, config, clips)
    hashes[str(banks.BASELINE)] = digest(banks.BASELINE)
    methods = list(clips[names[0]]["guides"])
    report = stats(rows, methods)
    report.update(
        predictions=prediction,
        hashes=hashes,
        manifest=digest(root / "frames.json"),
        decisions={n: c["decision"] for n, c in clips.items()},
        versus_jerk={m: paired(rows, "jerk", m) for m in ("paths", "blend", "reverse_only")},
        motions={m: stats([r for r in rows if r["motion"] == m], methods) for m in config["motions"]},
    )
    print(report["scores"], flush=True)
    Path("docs/benchmarks/blender-wrist-paths-confirm.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("The in-memory render requires a tmpfs temporary directory")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        trial(Path(work))
