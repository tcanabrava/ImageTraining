"""Flag frames whose fitted grips are at least half a local crop apart."""

import argparse
from math import dist
from pathlib import Path

from PIL import Image

from equipment_fitter.data import save_json
from palm_projection import FRACTION
import train_joint_grip as joint


def disagreements(first, second, size):
    if first.keys() != second.keys():
        raise ValueError("Both runs must cover the same frames")
    threshold = size * FRACTION / 2
    flagged = []
    for key, point in first.items():
        separation = dist(point, second[key])
        if separation >= threshold:
            flagged.append(dict(frame=key, distance_px=separation))
    return dict(
        count=len(first), threshold_px=threshold, flagged=sorted(flagged, key=lambda r: -r["distance_px"])
    )


def check(left, right):
    a, b = joint.read(left), joint.read(right)
    if a["seed"] == b["seed"] or any(
        a[k] != b[k]
        for k in ("method", "reference", "reference_grip", "reference_endpoint", "art", "category")
    ):
        raise ValueError("Compare two different seeds of the same fit")
    if [r["frame"] for r in a["frames"]] != [r["frame"] for r in b["frames"]]:
        raise ValueError("Frame order changed")
    with Image.open(left.parent / a["frames"][0]["layer"]) as layer:
        size = layer.width
    # Include the layer number so repeated source filenames stay distinct.
    points = [{r["layer"]: r["grip"] for r in run["frames"]} for run in (a, b)]
    return disagreements(*points, size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    save_json(args.output, check(args.first, args.second))
