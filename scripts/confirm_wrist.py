"""Render paired wrist motions on tmpfs, then fit independent clips from body alpha alone."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import subprocess
import tempfile

import fit_elbow
from confirm_joint_refit import render, score_clips, CONFIG
from probe_wrist import read, digest, stamp, solve, sources, CONTROLS

NEW = Path("configs/blender-adaptive-wrist.json")


def estimate(folder, name, n):
    ref = folder / Path(name).parent / "neutral/base.png"
    frames = [folder / f"{name}-{j}/base.png" for j in range(n)]
    clip = fit_elbow.fit(ref, frames)
    return solve(name, clip, folder, CONTROLS + ("joint", "steady", "smoother"))


def trial(temp, path):
    config = read(path)
    hashes = sources()
    for p in (
        path,
        Path("scripts/confirm_wrist.py"),
        Path("scripts/confirm_joint_refit.py"),
        Path("scripts/render_palm_anatomy.py"),
        Path("scripts/fit_elbow.py"),
    ):
        hashes[str(p)] = digest(p)
    render(temp, path)
    root = temp / "fresh"
    names = [
        f"fresh-{i}/{v}/{m}"
        for i in range(len(config["profiles"]))
        for v in config["views"]
        for m in config["motions"]
    ]
    print("Rendered", path, len(names), flush=True)
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        jobs = {n: pool.submit(estimate, root, n, config["phases"]) for n in names}
        clips = {n: j.result() for n, j in jobs.items()}
    prediction = stamp(clips)
    print("Frozen", path, prediction, flush=True)
    from score_wrist import describe, write, stats, banks

    rows = score_clips(temp, config, clips)
    hashes[str(banks.BASELINE)] = digest(banks.BASELINE)
    report = describe(rows, clips)
    report.update(
        predictions=prediction,
        hashes=hashes,
        manifest=digest(root / "frames.json"),
        per_clip={
            n: stats(
                [r for r in rows if r["folder"].rsplit("/", 1)[0].rsplit("-", 1)[0] == n], list(c["guides"])
            )
            for n, c in clips.items()
        },
    )
    if path == CONFIG:
        old = read(Path("docs/benchmarks/blender-joint-confirm.json"))
        for k in ("uniform", "joint", "steady", "smoother"):
            if report["scores"][k] != old["scores"][k]:
                raise ValueError(f"Different control for {k}")
    print(path, report["scores"], flush=True)
    write(report, "confirm" if path == NEW else "reversal")


if __name__ == "__main__":
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("The in-memory render requires a tmpfs temporary directory")
    for path in (NEW, CONFIG):
        with tempfile.TemporaryDirectory(dir="/tmp") as work:
            trial(Path(work), path)
