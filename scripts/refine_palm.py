"""Refine a 2D prediction using only pixels in a small window about the predicted grip."""

import numpy as np
import torch
from torch.nn import functional as F

from measure_palm_anatomy import digest
from palm_projection import CONFIG, OUTPUT, LocalPalm, native_window, rotation, sample
import train_joint_grip as joint


def frame(axis):
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("Degenerate projected axis")
    along = np.asarray(axis) / length
    return length, along, np.array([-along[1], along[0]])


def guide(grip, length, along, shear, width):
    side = np.array([-along[1], along[0]])
    return dict(
        origin=list(grip), axes=[list(length * along), list(shear * along + width * side), [0.0, 0.0]]
    )


def projected_guide(p):
    length, along, _ = frame(p[2:4])
    return guide(p[:2], length, along, *p[4:])


def load_local(mode, seed, hashes):
    path = OUTPUT / f"{mode}-{seed}.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state["config"], state["mode"], state["seed"]) != (joint.read(CONFIG), mode, seed):
        raise ValueError(f"Stale model {path}")
    model = LocalPalm()
    model.load_state_dict(state["model"])
    hashes[str(path)] = digest(path)
    return model.eval()


def orthogonal(estimate):
    u, _, v = torch.linalg.svd(estimate)
    flip = torch.linalg.det(u @ v).sign()
    adjusted = u.clone()
    adjusted[:, :, 2] *= flip[:, None]
    return adjusted @ v


def refine_batch(model, patches, relative, size, poses, aligned, offsets=(0.0,)):
    """Pose rows are [x, y, dx, dy] in canvas pixels. The auxiliary axes are dimensionless."""
    angle = torch.atan2(poses[:, 3], poses[:, 2]) if aligned else torch.zeros(len(poses))
    samples = []
    for offset in offsets:
        basis = rotation(angle + offset)
        patch = sample(patches, relative, poses.new_full((len(poses),), size), basis)
        delta, direction, axes = model(patch)
        world = torch.stack([delta * size, direction], 1) @ basis
        frame = torch.cat([axes[:, :, :2] @ basis, axes[:, :, 2:]], 2)
        samples.append(torch.cat([world.flatten(1), frame.flatten(1)], 1))
    mean = torch.stack(samples).mean(0)
    grip = poses[:, :2] + mean[:, :2]
    unit = F.normalize(mean[:, 2:4], dim=1)
    if not torch.isfinite(mean).all() or (unit.norm(dim=1) < 0.99).any():
        raise ValueError("Degenerate direction")
    axes = orthogonal(mean[:, 4:].reshape(-1, 3, 3))
    return grip, unit, axes


@torch.inference_mode()
def refine(model, images, poses, aligned=True, offsets=(0.0,)):
    poses = torch.as_tensor(poses, dtype=torch.float32)
    if len(poses) != len(images) or not len(poses):
        raise ValueError("Expect one pose per image")
    size = images[0].width
    if any(img.size != (size, size) for img in images):
        raise ValueError("Require one square canvas size")
    # Keep the window in pixel coordinates. For large inputs resize with a matching coordinate change.
    if size > 768:
        factor = 576 / size
        images = [img.resize((576, 576)) for img in images]
        poses = poses * factor
    else:
        factor = 1.0
    patches, starts = zip(*(native_window(img, p[:2]) for img, p in zip(images, poses, strict=True)))
    grip, unit, axes = refine_batch(
        model,
        torch.stack(patches),
        poses[:, :2] - torch.stack(starts),
        images[0].width,
        poses,
        aligned,
        offsets,
    )
    return grip.numpy() / factor, unit.numpy(), axes.numpy()


def projection(axes, source, pixels_per_unit):
    """Use only the neutral design's axis lengths. Shear and width match project_basis."""
    ref = np.array(source["axes"], dtype=float)
    ref[:, 2] *= pixels_per_unit
    a, b, c = np.linalg.norm(ref, axis=1)
    return projected_shape(axes, a, b, c)


def projected_shape(axes, a, b, c):
    d = axes[0, :2].astype(float)
    foreshortening = np.linalg.norm(d)
    d /= max(foreshortening, 1e-8)
    side = np.array([-d[1], d[0]])
    shear = b * (axes[1, :2] @ d)
    cross = b * (axes[1, :2] @ side)
    thickness = c * (axes[2, :2] @ side)
    width = np.copysign(max(0.5, np.hypot(cross, thickness)), cross)
    return max(0.5, a * foreshortening), shear, width


# Only the thickness-to-width ratio matters for relative projections. The training
# design mean is 0.215. Use a nominal width of 10 to stay above the renderer floor.
WIDTH = 10.0


def two_mark_pose(initial, grip, unit, axes, neutral_axes, reference_axis, use_length):
    ls, ss, ws = projected_shape(neutral_axes, 100.0, WIDTH, 0.21 * WIDTH)
    lt, st, wt = projected_shape(axes, 100.0, WIDTH, 0.21 * WIDTH)
    original = np.linalg.norm(reference_axis)
    ratio = lt / ls if use_length else np.linalg.norm(initial[2:]) / original
    # Cancel the inferred reference basis analytically. The neutral source uses
    # zero shear and positive nominal width in its own grip-aligned frame.
    return [
        *grip.tolist(),
        *(unit * original * ratio).tolist(),
        WIDTH * (st - ratio * ss) / ws,
        WIDTH * wt / ws,
    ]


def two_mark_source(source):
    axis = np.asarray(source["axes"][0][:2])
    side = WIDTH * np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
    return dict(origin=source["origin"][:2], axes=[axis.tolist(), side.tolist(), [0.0, 0.0]])
