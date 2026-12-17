"""Fresh MPFB motion test. Keep Blender renders and the private profile on tmpfs."""

import json
from hashlib import sha256
from pathlib import Path
import tempfile
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import fit_elbow
from probe_joint_refit import solve, read, digest

CONFIG = Path("configs/blender-refit.json")


def render(temp, config=CONFIG):
    profile = temp / "profile"
    extensions = profile / "extensions/user_default"
    extensions.mkdir(parents=True)
    (extensions / "mpfb").symlink_to(
        Path("data/cache/mpfb/mpfb2-2.0.18/src/mpfb").resolve(), target_is_directory=True
    )
    code = """import sys,bpy,json
from pathlib import Path
sys.path.insert(0,str(Path('scripts').resolve()))
import render_palm_anatomy as render
bpy.ops.preferences.addon_enable(module='bl_ext.user_default.mpfb')
render.fresh(json.loads(Path(sys.argv[-2]).read_text()),Path(sys.argv[-1]))
"""
    result = subprocess.run(
        [
            "blender",
            "-b",
            "-noaudio",
            "-t",
            "2",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python-expr",
            code,
            "--",
            str(config),
            str(temp),
        ],
        env=dict(os.environ, BLENDER_USER_RESOURCES=str(profile), ALSOFT_DRIVERS="null", TMPDIR=str(temp)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stdout[-2000:])


def estimate(folder, name, n):
    ref = folder / Path(name).parent / "neutral/base.png"
    frames = [folder / f"{name}-{j}/base.png" for j in range(n)]
    clip = fit_elbow.fit(ref, frames)
    result = solve(name, clip, folder, True)
    result["guides"]["steady"] = solve(name, clip, folder, False, steady=True)["guides"]["steady"]
    return result


def trial(temp):
    config = read(CONFIG)
    root = temp / "fresh"
    names = [f"fresh-0/{v}/{m}" for v in config["views"] for m in config["motions"]]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        jobs = {n: pool.submit(estimate, root, n, config["phases"]) for n in names}
        clips = {n: j.result() for n, j in jobs.items()}
    prediction = sha256(json.dumps(clips, sort_keys=True, allow_nan=False).encode()).hexdigest()
    print("Frozen", prediction, flush=True)
    from score_joint_refit import stats, paired

    rows = score_clips(temp, config, clips)
    methods = list(next(iter(clips.values()))["guides"])
    manifest_path = root / "frames.json"

    report = stats(rows, methods)
    report.update(
        predictions=prediction,
        config=digest(CONFIG),
        source=digest(Path(__file__)),
        solver=digest(Path("scripts/joint_refit.py")),
        manifest=digest(manifest_path),
        bridged={n: c["bridged"] for n, c in clips.items()},
        paired={m: paired(rows, m) for m in methods if m != "joint"},
        versus_bridge={m: paired(rows, "bridge", m) for m in methods if m != "bridge"},
        clips={
            n: stats([r for r in rows if r["folder"].rsplit("/", 1)[0].rsplit("-", 1)[0] == n], methods)
            for n in names
        },
    )
    print(report["scores"], flush=True)
    Path("docs/benchmarks/blender-joint-confirm.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def score_clips(temp, config, clips):
    """Load target layers only after all body tracks have been fitted."""
    from score_joint_refit import score, banks, depth

    root = temp / "fresh"
    from temporal_palm import flat
    import torch

    torch.set_num_threads(1)
    banks.initialize()
    refs = {}
    rows = []
    manifest = read(root / "frames.json")
    if manifest["config"] != config:
        raise ValueError("Changed inputs")
    folder = temp / "flat"
    for r in manifest["frames"]:
        k = Path(r["folder"])
        body = k.parent / "base.png"
        if not (folder / body).exists():
            (folder / body).parent.mkdir(parents=True, exist_ok=True)
            flat(banks.image(root / body)).save(folder / body)
        if r["reference"]:
            ref = next(c["neutral"] for n, c in clips.items() if n.startswith(str(k.parent.parent) + "/"))
            p = r["parts"][0]
            art = root / k / "unoccluded.png"
            mesh = depth.reconstruct(banks.image(art), p["origin"][:2], p["axes"][0][:2], ref, r["category"])
            refs[k.parent.parent / k.name] = (r, dict(art=digest(art), neutral=ref, solid=mesh))
    for name, c in clips.items():
        for design in config["designs"]:
            r, mesh = refs[Path(name).parent / design]
            frames = [
                x
                for x in manifest["frames"]
                if x["name"] == design and x["folder"].rsplit("/", 1)[0].rsplit("-", 1)[0] == name
            ]
            if len(frames) != config["phases"]:
                raise ValueError("Incomplete clip")
            rows.extend(score((root, folder, r, mesh, c, frames)))
    return rows


if __name__ == "__main__":
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("The in-memory render requires a tmpfs temporary directory")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        render(Path(work))
        print("Rendered", flush=True)
        trial(Path(work))
