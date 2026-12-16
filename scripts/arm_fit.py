"""Estimate grips from a full silhouette and reuse the two-mark renderer and clip tracker."""

import numpy as np
import torch

from arm_data import CONFIG, OUTPUT, interior, tile
from measure_palm_anatomy import digest
from refine_palm import load_local, refine
from temporal_palm import OFFSETS, aligned, flat, observe, proper, track, transforms
from train_arm import Arm, checkpoint
import train_joint_grip as joint


def forearm_ratio(points):
    """Least squares extension of elbow to wrist, fitted once on training poses."""
    grip, _, elbow, wrist = points.unbind(1)
    delta = wrist - elbow
    return float(((grip - wrist) * delta).sum() / delta.square().sum())


def extended(points, ratio):
    _, _, elbow, wrist = points.transpose(1, 0, 2)
    return wrist + ratio * (wrist - elbow)


def load(seed, mode, hashes):
    path = checkpoint(seed, mode)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["seed"], saved["mode"], saved["config"]) != (seed, mode, joint.read(CONFIG)):
        raise ValueError("Unexpected arm checkpoint")
    hashes[str(path)] = digest(path)
    model = Arm()
    model.load_state_dict(saved["model"])
    return model.eval()


def combine(points, rotations, size, clips):
    grips = []
    bases = []
    for sl in clips:
        g, b = track(points[:, sl], rotations[:, sl], size)
        grips.append(g)
        bases.append(b)
    return np.concatenate(grips), np.concatenate(bases)


def alternatives(images, points, grip_control, ratio, poses):
    prior = poses["track"]
    deep = np.array([interior(im, p[:2]) for im, p in zip(images, prior, strict=True)])

    def moved(grips):
        return [g.tolist() + p[2:] for g, p in zip(grips, prior, strict=True)]

    poses.update(
        grip_only=moved(grip_control), arm_point=moved(points[:, 0]), extension=moved(extended(points, ratio))
    )
    for name in ("grip_only", "arm_point", "extension", "global", "refined"):
        poses["fallback_" + name] = [p if d else b for p, d, b in zip(poses[name], deep, prior, strict=True)]
    poses["hybrid"] = [a if d else b for d, a, b in zip(deep, poses["global"], poses["refined"], strict=True)]
    return deep


def full_body(inputs, seed, mode, size, hashes):
    predicted, raw, direction, _ = load(seed, mode, hashes)(inputs)
    points = predicted.numpy().astype(float) * size
    unit = torch.nn.functional.normalize(direction, dim=1).numpy().astype(float)
    return points, unit, aligned(proper(raw.numpy().astype(float)), unit)


def body_inputs(reference, images):
    source = tile(joint.image(reference))
    return torch.from_numpy(np.stack([np.stack([tile(x), source]) for x in images]))


@torch.inference_mode()
def interior_fit(reference, paths, poses, prior_points, neutral, axis, hashes):
    """Run only the selected branch on an uninterrupted flat clip."""
    policy = joint.read(OUTPUT / "selection.json")
    if policy["selected"] != "fallback_global" or policy["config"] != joint.read(CONFIG):
        raise ValueError("Expected the frozen full-body fallback policy")
    images = [joint.image(p) for p in paths]
    size = images[0].width
    gate = [interior(im, p[:2]) for im, p in zip(images, poses, strict=True)]
    if not any(gate):
        return poses, prior_points, gate
    # The full trajectory contributes to the path even where the old output is retained.
    inputs = body_inputs(reference, images)
    draws = [full_body(inputs, seed, "arm", size, hashes) for seed in policy["config"]["seeds"]]
    if any(policy["hashes"].get(k) != h for k, h in hashes.items()):
        raise ValueError("A frozen full-body checkpoint changed")
    points = np.stack([d[0][:, 0] for d in draws])
    rotations = np.stack([d[2] for d in draws])
    replacement = transforms(*track(points, rotations, size), proper(neutral.mean(0)), axis)
    return (
        [a if d else b for a, b, d in zip(replacement, poses, gate, strict=True)],
        np.where(np.array(gate)[None, :, None], points, prior_points),
        gate,
    )


@torch.inference_mode()
def proposals(reference, paths, grip, axis, clips, ratio, hashes, *, observations=None):
    cfg = joint.read(CONFIG)
    images = [joint.image(p) for p in paths]
    size = images[0].width
    inputs = body_inputs(reference, images)
    frames = [flat(im) for im in images]
    seeds = cfg["seeds"]
    old = observations
    if old is None:
        old = [
            observe(reference, paths, grip, np.add(grip, axis), seed, "silhouette", hashes) for seed in seeds
        ]
    neutral = proper(np.mean([d["neutral"] for d in old], axis=0))
    prior = combine(np.stack([d["grips"] for d in old]), np.stack([d["bases"] for d in old]), size, clips)
    poses = {"track": transforms(*prior, neutral, axis)}
    local = [load_local("silhouette", seed, hashes) for seed in seeds]
    estimates = {}
    for mode, suffix in (("arm", ""), ("grip", "_control")):
        raw_points, rotations, corrected, bases = [], [], [], []
        for seed, refiner in zip(seeds, local, strict=True):
            points, unit, rotation = full_body(inputs, seed, mode, size, hashes)
            raw_points.append(points)
            rotations.append(rotation)
            # Re-read native pixels around the global grip. This path never sees the true location.
            g, u, r = refine(refiner, frames, np.column_stack([points[:, 0], unit]), offsets=OFFSETS)
            corrected.append(g.astype(float))
            bases.append(aligned(r.astype(float), u.astype(float)))
        estimates[mode] = np.mean(raw_points, axis=0)
        coarse = combine(np.stack(raw_points)[:, :, 0], np.stack(rotations), size, clips)
        refined = combine(np.stack(corrected), np.stack(bases), size, clips)
        # Both starts use the same local refinement. Resolve disagreement using clip continuity.
        paired = [np.stack(values) for values in zip(prior, refined, strict=True)]
        fused = combine(*paired, size, clips)
        for name, path in (("global", coarse), ("refined", refined), ("fused", fused)):
            poses[name + suffix] = transforms(*path, neutral, axis)
    deep = alternatives(images, estimates["arm"], estimates["grip"][:, 0], ratio, poses)
    return poses, estimates["arm"], deep
