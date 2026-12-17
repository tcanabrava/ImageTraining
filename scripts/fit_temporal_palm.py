"""Fit an aligned RGBA layer to one uninterrupted clip in the supplied frame order."""

from hashlib import sha256

import numpy as np
import torch

from equipment_fitter.data import save_json
from fit_local_palm import arguments, export_layer
import measure_orientation_banks as banks
from measure_palm_anatomy import digest
from palm_projection import FRACTION
from refine_palm import two_mark_source
from temporal_palm import CONFIG, OUTPUT, observe, options, key_directions, fixed_position
import train_joint_grip as joint


@torch.inference_mode()
def fit(
    reference,
    art,
    frames,
    grip,
    endpoint,
    category,
    style,
    output,
    method="selected",
    directions=None,
    fixed_grip=None,
):
    policy = joint.read(OUTPUT / "selection.json")
    cfg = joint.read(CONFIG)
    if cfg != policy["config"]:
        raise ValueError("Unexpected temporal configuration")
    if method == "selected":
        method = policy["selected"]
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    use_review = method in (
        "consensus",
        "joint",
        "routed",
        "residual",
        "context",
        "shared",
        "bidirectional",
        "bounded",
        "coast",
        "cap",
        "history",
        "paired",
        "lookahead",
        "grip_residual",
        "geometry",
    )
    if (method == "interior" or use_review) and style != "flat":
        raise ValueError(f"{method} is calibrated for flat inputs only")
    mode = {"flat": "silhouette", "studio": "large"}[style]
    layer = joint.image(art)
    size = layer.width
    if layer.size != joint.image(reference).size:
        raise ValueError("Neutral artwork and body must share the same canvas")
    axis = np.subtract(endpoint, grip)
    source = two_mark_source(dict(origin=grip, axes=[axis]))
    states = [observe(reference, frames, grip, endpoint, seed, mode, hashes) for seed in cfg["seeds"]]
    if any(policy["hashes"][key] != value for key, value in hashes.items()):
        raise ValueError("A frozen checkpoint changed")
    points, bases, refs = [np.stack([v[k] for v in states]) for k in ("grips", "bases", "neutral")]
    if use_review:
        from palm_consensus import consensus_fit

        poses, risk, reviewer, rule, applied = consensus_fit(
            reference, frames, grip, axis, states, hashes, method=method
        )
    else:
        poses = options(points, bases, refs, axis, size)["track" if method == "interior" else method]
    if method == "interior":
        from arm_fit import interior_fit

        poses, points, gate = interior_fit(reference, frames, poses, points, refs, axis, hashes)
    if directions is not None:
        poses = key_directions(poses, directions)
    if fixed_grip is not None:
        poses = fixed_position(poses, fixed_grip)
    banks.initialize()
    output.mkdir(parents=True, exist_ok=True)
    uses_motion = method in (
        "bidirectional",
        "bounded",
        "coast",
        "cap",
        "history",
        "paired",
        "lookahead",
        "grip_residual",
        "geometry",
    )
    results = []
    distinct = set()
    for i, (frame, p) in enumerate(zip(frames, poses, strict=True)):
        unit = np.array(p[2:4]) / np.linalg.norm(p[2:4])
        image = joint.image(frame)
        distinct.add(sha256(joint.image_channels(image).tobytes()).digest())
        row = export_layer(output, i, layer, source, image, category, frame, p, unit)
        gap = float(np.linalg.norm(points[0, i] - points[1, i]))
        if use_review:
            row.update(
                initial_seed_distance_px=gap,
                arc_applied=not uses_motion and bool(applied[i]),
                review_score=float(risk[i]),
                review=bool(risk[i] >= reviewer["threshold"]),
            )
            if uses_motion:
                row["motion_repaired"] = bool(applied[i])
        else:
            row.update(seed_distance_px=gap, review=gap >= size * FRACTION / 2)
        if method == "interior":
            row.update(full_body=gate[i], review=row["review"] or gate[i])
        results.append(row)
    result = dict(
        reference=str(reference),
        art=str(art),
        reference_grip=grip,
        reference_endpoint=endpoint,
        method=method,
        seeds=cfg["seeds"],
        style=style,
        category=category,
        checkpoints=hashes,
        directions=directions,
        fixed_grip=fixed_grip,
        identical_inputs=len(frames) > 1 and len(distinct) == 1,
        frames=results,
    )
    if use_review:
        result.update(rule=rule, review_threshold=reviewer["threshold"])
    save_json(output / "placements.json", result)
    return result


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--style", choices=("studio", "flat"), required=True)
    parser.add_argument(
        "--method",
        choices=(
            "selected",
            "interior",
            "consensus",
            "joint",
            "routed",
            "residual",
            "context",
            "shared",
            "bidirectional",
            "bounded",
            "coast",
            "cap",
            "history",
            "paired",
            "lookahead",
            "grip_residual",
            "geometry",
            "independent",
            "track",
            "adaptive",
            "strong",
            "uniform",
        ),
        default="selected",
    )
    parser.add_argument(
        "--directions",
        type=float,
        nargs=2,
        metavar=("FIRST", "LAST"),
        help="Override direction with the shortest turn between two clockwise screen angles in degrees.",
    )
    parser.add_argument(
        "--fixed-grip",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="For a stationary hand, pin the grip to one pixel position throughout the clip.",
    )
    torch.set_num_threads(2)
    result = fit(**vars(parser.parse_args()))
    if result["identical_inputs"] and result["directions"] is None:
        print(
            "All clean frames are identical. If the wrist turns, supply --directions FIRST LAST in degrees."
        )
