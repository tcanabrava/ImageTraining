"""Fit a neutral RGBA reference and ordered clip, or prepare the reserved skeleton baseline."""

import argparse
import json
from pathlib import Path
import elbow_fit
import shoulder_fit
from solve_elbow import inputs, skeleton, Surface


def fit(reference, frames):
    original = skeleton.fit([reference, *frames])
    return extend(original, [skeleton.alpha(p) for p in frames])


def extend(original, images):
    surface = Surface()
    poses = elbow_fit.fit(surface, original, images)
    poses["estimates"]["shoulder"] = shoulder_fit.fit(
        surface, original, images, poses["estimates"]["local"], poses["costs"]
    )
    original["flagged"] = shoulder_fit.flagged(poses["costs"]).tolist()
    original["estimates"].update(poses["estimates"])
    original["choices"] = poses["choices"]
    return original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserved-base", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--frames", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.reserved_base:
        if args.reference or args.frames or args.output:
            parser.error("Use --reserved-base alone")
        path, folder = inputs("reserved")
        if path.exists():
            parser.error("Reserved baseline already exists")
        result = skeleton.batch(folder)
    else:
        if not (args.reference and args.frames and args.output):
            parser.error("Supply --reference, --frames and --output together")
        path = args.output
        if path.exists():
            parser.error("Output already exists")
        result = fit(args.reference, args.frames)
    with path.open("x") as out:
        json.dump(result, out)
