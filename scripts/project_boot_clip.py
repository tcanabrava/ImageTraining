"""Project aligned boots onto a fixed-camera sequence with stationary hips."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from boot_fit import split_warp
from boot_overlap import near_profile, reference_parts, transfer
from garment_skeleton import rig
from leg_track import rasterizer, track
from project_garment import premult, straight


def build(root):
    """Build the rasterizer and a generic template once per run in scratch space."""
    extensions = root / "profile/extensions/user_default"
    extensions.mkdir(parents=True, exist_ok=True)
    if not (extensions / "mpfb").exists():
        (extensions / "mpfb").symlink_to(
            Path("data/cache/mpfb/mpfb2-2.0.18/src/mpfb").resolve(strict=True), target_is_directory=True
        )
    subprocess.run(
        ["g++", "-O3", "-shared", "-fPIC", "scripts/leg_raster.cpp", "-o", root / "leg.so"], check=True
    )
    subprocess.run(
        [
            "blender",
            "-b",
            "--factory-startup",
            "-t",
            "4",
            "--python-exit-code",
            "1",
            "--python",
            "scripts/export_leg_template.py",
            "--",
            root / "template.npz",
        ],
        env=dict(
            os.environ, BLENDER_USER_RESOURCES=str(root / "profile"), ALSOFT_DRIVERS="null", TMPDIR=str(root)
        ),
        check=True,
    )


def tile(path):
    with Image.open(path) as im:
        if im.size != (96, 96) or "A" not in im.getbands():
            raise ValueError(f"Expected a 96 x 96 tile with alpha at {path}")
        return premult(im.convert("RGBA"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joints", type=Path, required=True, help="Neutral body landmark JSON")
    parser.add_argument("--art", type=Path, required=True, help="Aligned neutral pair of boots")
    parser.add_argument("--output", type=Path, required=True, help="New directory for numbered RGBA layers")
    parser.add_argument("--mode", choices=("single", "tracked"), default="single")
    parser.add_argument(
        "--overlap",
        action="store_true",
        help="Allow matching boots to share reference pixels and rotate near profile",
    )
    parser.add_argument("poses", nargs="+", type=Path, help="Bare body tiles in playback order")
    args = parser.parse_args()
    q = rig(json.loads(args.joints.read_text()), 96)
    art = tile(args.art)
    y = np.stack([tile(p)[..., 3] for p in args.poses])
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        build(root)
        paths = track(dict(np.load(root / "template.npz")), rasterizer(root / "leg.so"), q, y)
    args.output.mkdir()
    parts = reference_parts(art, q) if args.overlap else None
    for i, p in enumerate(paths[args.mode]):
        layer = transfer(parts, q, p, near_profile(q)) if parts is not None else split_warp(art, q, p)
        straight(layer).save(args.output / f"{i:04d}.png")
