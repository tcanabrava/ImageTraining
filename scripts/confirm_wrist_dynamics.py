"""Fresh wrist acceleration test with all Blender renders on tmpfs."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from pathlib import Path
import tempfile
import subprocess

from confirm_joint_refit import render, score_clips
import fit_elbow
from probe_wrist_paths import estimate, digest, surface
from probe_wrist import read, stamp
from wrist_dynamics import extend


def predict(folder, name, n):
    ref = folder / Path(name).parent / "neutral/base.png"
    frames = [folder / f"{name}-{j}/base.png" for j in range(n)]
    return extend(surface(), estimate(fit_elbow.fit(ref, frames), name, folder))


def trial(temp):
    path = Path("configs/blender-wrist-dynamics.json")
    config = read(path)
    paths = [path] + [
        Path(f"scripts/{k}.py")
        for k in (
            "wrist_dynamics",
            "wrist_consensus",
            "wrist_paths",
            "confirm_wrist_dynamics",
            "score_wrist_dynamics",
            "confirm_joint_refit",
            "score_joint_refit",
            "render_palm_anatomy",
            "skeleton_fit",
            "joint_refit",
            "fit_elbow",
            "probe_wrist_paths",
        )
    ]
    hashes = {str(p): digest(p) for p in paths}
    render(temp, path)
    print("Rendered", flush=True)
    root = temp / "fresh"
    names = [
        f"fresh-{i}/{v}/{m}"
        for i in range(len(config["profiles"]))
        for v in config["views"]
        for m in config["motions"]
    ]
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        jobs = {n: pool.submit(predict, root, n, config["phases"]) for n in names}
        clips = {n: j.result() for n, j in jobs.items()}
    prediction = stamp(clips)
    print("Frozen", prediction, flush=True)
    from score_wrist_dynamics import summarize, stats, banks

    rows = score_clips(temp, config, clips)
    hashes[str(banks.BASELINE)] = digest(banks.BASELINE)
    methods = list(clips[names[0]]["guides"])
    report = summarize(rows, methods)
    report.update(
        predictions=prediction,
        hashes=hashes,
        manifest=digest(root / "frames.json"),
        by_clip={
            n: stats([r for r in rows if r["folder"].rsplit("/", 1)[0].rsplit("-", 1)[0] == n], methods)
            for n in names
        },
        motions={m: stats([r for r in rows if r["motion"] == m], methods) for m in config["motions"]},
    )
    if any(v["layers"] != config["phases"] * len(config["designs"]) for v in report["by_clip"].values()):
        raise ValueError("Incomplete clip")
    print(report["scores"], flush=True)
    Path("docs/benchmarks/blender-wrist-dynamics-confirm.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("Need RAM-backed /tmp")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        trial(Path(work))
