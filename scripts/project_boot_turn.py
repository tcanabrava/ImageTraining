"""Reconstruct turning boots from one aligned drawing and a sequence of clean body tiles."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

import boot_joint
import boot_solids
import boot_visibility
from garment_skeleton import rig
from leg_identity import anchor_frame, link_legs, side_mask
from leg_shading import shaded_legs, visible_side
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


def save_identity(root, points, output, left_ankle=None, bare=None, occlusion=False):
    evidence = None
    if bare is None:
        corrected, changed = link_legs(points, guard_ends=True, left_ankle=left_ankle)
    else:
        corrected, changed, evidence = shaded_legs(points, bare)
    frame = anchor_frame(points)
    labels = {
        "anchor_frame": frame,
        "anchor_candidates": points[frame, 12:14].tolist(),
        "left_ankle_input": left_ankle,
        "order": ["left_knee", "right_knee", "left_ankle", "right_ankle", "left_toe", "right_toe"],
        "exchanged_frames": np.flatnonzero(changed).tolist(),
        "xy": corrected[:, 10:16].tolist(),
    }
    if evidence is not None:
        labels["shading"] = evidence
    labels["occlusion"] = occlusion or bare is not None
    (root / "legs.json").write_text(json.dumps(labels, indent=2) + "\n")
    (root / "sides").mkdir()
    colors = np.array([[0, 0, 0, 0], [255, 0, 0, 255], [0, 0, 255, 255]], np.uint8)
    classify = visible_side if labels["occlusion"] else side_mask
    for i, (layer, pose) in enumerate(zip(output, corrected, strict=True)):
        mask = classify(np.asarray(layer)[..., 3], pose)
        Image.fromarray(colors[mask]).save(root / "sides" / f"{i:04d}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Neutral bare body")
    parser.add_argument("--joints", type=Path, required=True, help="Neutral body landmark JSON")
    parser.add_argument("--art", type=Path, required=True, help="Aligned neutral pair of matching boots")
    parser.add_argument("--output", type=Path, required=True, help="New directory for numbered RGBA layers")
    parser.add_argument("poses", nargs="+", type=Path, help="Bare body tiles in playback order")
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument(
        "--boot-joint",
        action="store_true",
        help="Refine rounded boot dimensions and both ankle poses together (experimental, includes --boot-shape)",
    )
    geometry.add_argument(
        "--boot-shape",
        action="store_true",
        help="Choose between depth-tested shells and rounded solids from the neutral drawing (includes --refine-feet)",
    )
    geometry.add_argument(
        "--boot-depth",
        action="store_true",
        help="Blend the refined turn fit with depth-tested boot coverage (experimental, includes --refine-feet)",
    )
    parser.add_argument(
        "--refine-feet",
        action="store_true",
        help="Revisit competing leg and foot poses before transferring turning boots (slower)",
    )
    parser.add_argument(
        "--surface-only", action="store_true", help="Skip blending with the previous one-view fit"
    )
    parser.add_argument(
        "--leg-identity",
        action="store_true",
        help="Also write experimental leg tracks and red/blue side masks",
    )
    parser.add_argument(
        "--leg-occlusion",
        action="store_true",
        help="Write leg tracks and give the nearer leg priority on overlapping boot pixels",
    )
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument(
        "--leg-shading",
        action="store_true",
        help="Use bare RGB to orient tracks and favor the near leg in overlapping boot regions",
    )
    direction.add_argument(
        "--left-ankle",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="Orient the leg tracks using the left ankle on the anchor_frame from legs.json",
    )
    args = parser.parse_args()
    shape = args.boot_shape or args.boot_joint
    depth = args.boot_depth or shape
    if depth and args.surface_only:
        parser.error("Depth fitting uses the full blended transfer and excludes --surface-only")
    if args.left_ankle is not None and not np.isfinite(args.left_ankle).all():
        parser.error("--left-ankle requires finite coordinates")
    q = rig(json.loads(args.joints.read_text()), 96)
    source = tile(args.source)[..., 3]
    art = tile(args.art)
    y = np.stack([tile(p)[..., 3] for p in args.poses])
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        build(root)
        build_body(root)
        coverage = None
        if depth:
            boot_visibility.build(root)
            method = boot_solids.coverage if args.boot_shape else boot_visibility.coverage
            if args.boot_joint:
                method = partial(boot_joint.coverage, source=source, targets=y)
            coverage = partial(method, paint=boot_visibility.painter(root / "depth.so"))
        yaw, points, results = predict(
            dict(np.load(root / "template.npz")),
            dict(np.load(root / "body.npz")),
            rasterizer(root / "leg.so"),
            q,
            source,
            y,
            {"boots": art},
            refine_feet=args.refine_feet or depth,
            coverage=coverage,
        )
        output = results["boots"]["combined"]
        if yaw.any() and not args.surface_only:
            original = estimate(
                dict(np.load(root / "template.npz")), rasterizer(root / "leg.so"), q, source, y
            )["refined"]
            output = [blend(a, b) for a, b in zip(layers(art, q, original), output, strict=True)]
            if depth:
                masks = results["boots"]["coverage"]["selected" if shape else "depth_shift"]
                output = [boot_visibility.composite(im, mask) for im, mask in zip(output, masks, strict=True)]
    args.output.mkdir()
    if shape and yaw.any():
        decision = results["boots"]["coverage"]["decision"]
        (args.output / "shape.json").write_text(json.dumps(decision, indent=2) + "\n")
    (args.output / "yaw.json").write_text(json.dumps(yaw.tolist()) + "\n")
    for i, im in enumerate(output):
        im.save(args.output / f"{i:04d}.png")
    if args.leg_identity or args.leg_shading or args.leg_occlusion or args.left_ankle is not None:
        bare = None
        if args.leg_shading:
            frames = []
            for path in args.poses:
                with Image.open(path) as image:
                    frames.append(np.asarray(image.convert("RGBA")))
            bare = np.stack(frames)
        save_identity(args.output, points, output, args.left_ankle, bare, args.leg_occlusion)
