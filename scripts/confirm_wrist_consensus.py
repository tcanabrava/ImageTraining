"""Score the fixed wrist rules on new or previously examined motions in RAM."""

import argparse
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
from wrist_consensus import extend


def predict(folder, name, n):
    ref = folder / Path(name).parent / "neutral/base.png"
    frames = [folder / f"{name}-{j}/base.png" for j in range(n)]
    base = estimate(fit_elbow.fit(ref, frames), name, folder)
    return extend(surface(), base)


def trial(temp, replay, verify_repeat):
    config_path = Path(
        "configs/blender-wrist-paths.json" if replay else "configs/blender-wrist-consensus.json"
    )
    config = read(config_path)
    paths = [config_path] + [
        Path(f"scripts/{k}.py")
        for k in (
            "confirm_wrist_consensus",
            "render_palm_anatomy",
            "wrist_consensus",
            "wrist_paths",
            "probe_wrist_paths",
            "confirm_joint_refit",
            "joint_refit",
            "fit_elbow",
            "skeleton_fit",
            "score_joint_refit",
            "score_wrist_consensus",
        )
    ]
    hashes = {str(p): digest(p) for p in paths}
    render(temp, config_path)
    print("Rendered", flush=True)
    root = temp / "fresh"
    names = [
        f"fresh-{i}/{v}/{m}"
        for i in range(len(config["profiles"]))
        for v in config["views"]
        for m in config["motions"]
    ]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        jobs = {n: pool.submit(predict, root, n, config["phases"]) for n in names}
        clips = {n: j.result() for n, j in jobs.items()}
    prediction = stamp(clips)
    print("Frozen", prediction, flush=True)
    from score_wrist_consensus import summarize, verify, banks

    rows = score_clips(temp, config, clips)
    if len(rows) != len(names) * config["phases"] * len(config["designs"]):
        raise ValueError("Incomplete test")
    hashes[str(banks.BASELINE)] = digest(banks.BASELINE)
    report = summarize(rows, clips)
    from score_joint_refit import stats

    report["by_clip"] = {
        n: stats(
            [r for r in rows if r["folder"].rsplit("/", 1)[0].rsplit("-", 1)[0] == n],
            list(c["guides"]),
        )
        for n, c in clips.items()
    }
    report.update(
        predictions=prediction,
        hashes=hashes,
        manifest=digest(root / "frames.json"),
        decisions={n: c["decision"] for n, c in clips.items()},
    )
    if replay:
        verify(report, read(Path("docs/benchmarks/blender-wrist-paths-confirm.json")))
    print(report["scores"], flush=True)
    suffix = "repeat" if replay else "confirm"
    path = Path(f"docs/benchmarks/blender-wrist-consensus-{suffix}.json")
    if verify_repeat:
        old = read(path)
        if any(report[k] != old[k] for k in old if k != "hashes"):
            raise ValueError("Repeat changed predictions, manifest or scores")
        print("Reproduced prior run", flush=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--verify-repeat", action="store_true", help="Compare against an existing report")
    args = parser.parse_args()
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("The in-memory render requires a tmpfs temporary directory")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        trial(Path(work), args.replay, args.verify_repeat)
