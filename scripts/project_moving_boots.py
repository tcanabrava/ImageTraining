"""Fit matching boots to a moving clip using an aligned neutral body and a fixed view."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from boot_overlap import near_profile, reference_parts, transfer
from garment_skeleton import rig
from leg_track import rasterizer
from moving_legs import estimate
from project_boot_clip import build, tile
from project_garment import straight


def layers(art, q, points):
    parts = reference_parts(art, q)
    rotate = near_profile(q)
    for p in points:
        yield straight(transfer(parts, q, p, rotate))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Neutral body tile with alpha")
    parser.add_argument("--joints", type=Path, required=True, help="Neutral body landmark JSON")
    parser.add_argument("--art", type=Path, required=True, help="Aligned neutral pair of matching boots")
    parser.add_argument("--output", type=Path, required=True, help="New directory for numbered RGBA layers")
    parser.add_argument("poses", nargs="+", type=Path, help="Bare body tiles in playback order")
    args = parser.parse_args()
    q = rig(json.loads(args.joints.read_text()), 96)
    source = tile(args.source)[..., 3]
    art = tile(args.art)
    y = np.stack([tile(p)[..., 3] for p in args.poses])
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        build(root)
        points = estimate(dict(np.load(root / "template.npz")), rasterizer(root / "leg.so"), q, source, y)[
            "refined"
        ]
    args.output.mkdir()
    for i, image in enumerate(layers(art, q, points)):
        image.save(args.output / f"{i:04d}.png")
