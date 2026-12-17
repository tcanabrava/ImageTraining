"""Fit isolated clips from ordered alpha images. No access to benchmark manifests or poses."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from multiprocessing import get_context

import numpy as np
from PIL import Image
import skeleton_fit as solver

ROOT = solver.ROOT


def source(replay):
    return Path("runs/blender-palm-gripgate" if replay else "runs/blender-palm-radial") / "fresh-test/flat"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def protocol():
    paths = [
        Path(__file__),
        Path(solver.__file__),
        Path("scripts/export_skeleton.py"),
        Path("scripts/skeleton_edges.cpp"),
    ]
    return dict(
        scripts={p.name: digest(p) for p in paths},
        templates=sha256("".join(digest(ROOT / f"model/{i}.npz") for i in range(81)).encode()).hexdigest(),
    )


def alpha(path):
    with Image.open(path) as im:
        return np.array(im.getchannel("A"))


def fit(paths):
    ref, *frames = paths
    inputs = [alpha(p) for p in paths]
    model = solver.Surface()
    result = solver.solve(model, inputs[0], inputs[1:])
    result["input_hashes"] = [sha256(a.tobytes()).hexdigest() for a in inputs]
    return result


def batch(directory):
    tasks = {}
    for ref in sorted(directory.glob("*/*/neutral/base.png")):
        folder = ref.parent.parent
        for start in sorted(folder.glob("*-0/base.png")):
            name = start.parent.name[:-2]
            paths = sorted(
                folder.glob(f"{name}-*/base.png"), key=lambda p: int(p.parent.name.rsplit("-", 1)[1])
            )
            if not paths or any(p.parent.name != f"{name}-{i}" for i, p in enumerate(paths)):
                raise ValueError("Non-contiguous clip")
            tasks[str(folder.relative_to(directory) / name)] = [ref, *paths]
    if not tasks:
        raise ValueError("Missing clip inputs")
    with get_context("spawn").Pool(8) as pool:
        clips = {}
        for name, result in zip(tasks, pool.imap(fit, tasks.values()), strict=True):
            clips[name] = result
            print(
                name,
                round(result["neutral_error"], 3),
                *[round(np.mean(s["distances"]), 3) for s in result["estimates"].values()],
                flush=True,
            )
    return dict(protocol=protocol(), clips=clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--frames", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if bool(args.reference) != bool(args.frames):
        parser.error("Provide a reference and ordered frames together")
    if args.reference and (args.replay or not args.output):
        parser.error("Use --output with custom inputs and omit --replay")
    if not args.output:
        args.output = ROOT / ("replay-tracks.json" if args.replay else "tracks.json")
    if args.output.exists():
        parser.error("Output already exists")
    data = fit([args.reference, *args.frames]) if args.frames else batch(source(args.replay))
    args.output.write_text(json.dumps(data, indent=2))
    print("Frozen", args.output, digest(args.output))
