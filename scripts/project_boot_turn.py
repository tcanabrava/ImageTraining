"""Reconstruct turning boots from one aligned drawing and a sequence of clean body tiles."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from garment_skeleton import rig
from leg_track import rasterizer
from project_boot_clip import build, tile
from turn_boot import predict, blend
from moving_legs import estimate
from project_moving_boots import layers


def build_body(root):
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
            "scripts/export_turn_body.py",
            "--",
            root / "body.npz",
        ],
        env=dict(
            os.environ, BLENDER_USER_RESOURCES=str(root / "profile"), ALSOFT_DRIVERS="null", TMPDIR=str(root)
        ),
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Neutral bare body")
    parser.add_argument("--joints", type=Path, required=True, help="Neutral body landmark JSON")
    parser.add_argument("--art", type=Path, required=True, help="Aligned neutral pair of matching boots")
    parser.add_argument("--output", type=Path, required=True, help="New directory for numbered RGBA layers")
    parser.add_argument("poses", nargs="+", type=Path, help="Bare body tiles in playback order")
    parser.add_argument(
        "--surface-only", action="store_true", help="Skip blending with the previous one-view fit"
    )
    args = parser.parse_args()
    q = rig(json.loads(args.joints.read_text()), 96)
    source = tile(args.source)[..., 3]
    art = tile(args.art)
    y = np.stack([tile(p)[..., 3] for p in args.poses])
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        build(root)
        build_body(root)
        yaw, points, results = predict(
            dict(np.load(root / "template.npz")),
            dict(np.load(root / "body.npz")),
            rasterizer(root / "leg.so"),
            q,
            source,
            y,
            {"boots": art},
        )
        output = results["boots"]["combined"]
        if yaw.any() and not args.surface_only:
            original = estimate(
                dict(np.load(root / "template.npz")), rasterizer(root / "leg.so"), q, source, y
            )["refined"]
            output = [blend(a, b) for a, b in zip(layers(art, q, original), output, strict=True)]
    args.output.mkdir()
    (args.output / "yaw.json").write_text(json.dumps(yaw.tolist()) + "\n")
    for i, im in enumerate(output):
        im.save(args.output / f"{i:04d}.png")
