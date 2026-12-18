"""Choose among aligned neutral views for a turning clip."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.ndimage import shift

from garment_skeleton import rig
from leg_track import rasterizer
from moving_legs import estimate, translation
from project_boot_clip import build, tile
from project_moving_boots import layers


def choose(sources, targets):
    """Match the entire outline above the hips after correcting for translation."""
    costs = []
    for q, source in sources:
        stop = int(q[8:10, 1].mean())
        row = []
        for target in targets:
            delta = translation(source, target, q)
            aligned = shift(target, -delta[::-1], order=1, mode="grid-constant")
            row.append(np.square(aligned[:stop] - source[:stop]).sum())
        costs.append(row)
    return np.argmin(costs, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        nargs=3,
        metavar=("BODY", "JOINTS", "BOOTS"),
        type=Path,
        action="append",
        required=True,
        help="Repeat with a bare neutral tile, landmarks and matching pair of boots for each facing",
    )
    parser.add_argument("--output", type=Path, required=True, help="New directory for numbered RGBA layers")
    parser.add_argument("poses", nargs="+", type=Path, help="Bare body tiles in playback order")
    args = parser.parse_args()
    sources = [
        (rig(json.loads(joints.read_text()), 96), tile(body)[..., 3]) for body, joints, _ in args.reference
    ]
    targets = np.stack([tile(p)[..., 3] for p in args.poses])
    selected = choose(sources, targets)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        build(root)
        template = dict(np.load(root / "template.npz"))
        draw = rasterizer(root / "leg.so")
        output = {}
        for index in np.unique(selected):
            q, source = sources[index]
            art = tile(args.reference[index][2])
            points = estimate(template, draw, q, source, targets)["refined"]
            frames = np.flatnonzero(selected == index)
            output.update(zip(frames, layers(art, q, points[frames]), strict=True))
    args.output.mkdir()
    (args.output / "facings.json").write_text(json.dumps(selected.tolist()) + "\n")
    for i in range(len(targets)):
        output[i].save(args.output / f"{i:04d}.png")
