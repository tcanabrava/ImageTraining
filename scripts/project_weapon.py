"""Project a marked neutral weapon into an ordered clip from fit_elbow.py."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

import weapon_depth as depth


def project(track, method, art, category, grip, axis_point, bodies, output):
    neutral = track["neutral"]
    guides = track["estimates"][method]["guides"]
    origin = np.asarray(grip, dtype=float)
    axis = np.asarray(axis_point) - origin
    if not np.isfinite(origin).all() or not guides:
        raise ValueError("Expected a finite grip and at least one frame")
    if bodies:
        if len(bodies) != len(guides):
            raise ValueError("Supply one body per pose")
        for path, stamp in zip(bodies, track["input_hashes"][1:], strict=True):
            with Image.open(path) as body:
                if body.size != art.size or sha256(body.getchannel("A").tobytes()).hexdigest() != stamp:
                    raise ValueError(f"Body size, silhouette or order differs from the track at {path}")
        import torch
        import measure_orientation_banks as banks

        banks.initialize()

    rgb = depth.texture(art)
    mesh = depth.reconstruct(art, origin, axis, neutral, category)
    offset = origin - np.array(neutral[0][:2])
    output.mkdir(parents=True, exist_ok=False)
    frames = []
    for i, guide in enumerate(guides):
        center = np.array(guide[0][:2]) + offset
        layer = depth.render(mesh, rgb, origin, neutral, center, guide)
        frame = dict(grip=center.tolist(), guide=guide, full=f"{i:04d}-full.png")
        layer.save(output / frame["full"])
        if bodies:
            with torch.inference_mode():
                visible = banks.apply_visibility(
                    banks.visibility,
                    banks.image(bodies[i]),
                    layer,
                    category,
                    banks.CPU,
                    banks.thresholds[category]["threshold"],
                )
            frame["visible"] = f"{i:04d}-visible.png"
            visible.save(output / frame["visible"])
        frames.append(frame)
    result = dict(
        category=category,
        method=method,
        origin=grip,
        axis=axis.tolist(),
        neutral=neutral,
        mesh=mesh,
        frames=frames,
    )
    (output / "projection.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, required=True)
    parser.add_argument("--method", default="shoulder")
    parser.add_argument("--art", type=Path, required=True, help="Unoccluded neutral RGBA layer")
    parser.add_argument("--category", choices=("sword", "axe"), required=True)
    parser.add_argument("--grip", type=float, nargs=2, required=True)
    parser.add_argument(
        "--axis-point", type=float, nargs=2, required=True, help="Second mark in image pixels"
    )
    parser.add_argument("--bodies", nargs="+", type=Path, help="Ordered RGBA frames for visibility")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    track = json.loads(args.track.read_text())
    if args.method not in track["estimates"]:
        parser.error("Choose a method from " + ", ".join(track["estimates"]))
    if args.output.exists():
        parser.error("Supply a new output directory")
    with Image.open(args.art) as art:
        project(track, args.method, art, args.category, args.grip, args.axis_point, args.bodies, args.output)
