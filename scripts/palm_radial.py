"""Refine a frozen grip using directional silhouette evidence in the fitted hand frame."""

from pathlib import Path

import numpy as np
import torch

import palm_gripgate as gate
import palm_lookahead as look
import palm_residual as ridge

OUTPUT = Path("runs/blender-palm-radial")
CONFIG = Path("configs/blender-palm-radial.json")
MODEL = OUTPUT / "position.pt"

# Compare target coordinates and silhouette information independently.
RADII = (0.011, 0.022, 0.045, 0.065, 0.09, 0.135)
METHODS = ("lookahead", "geometry", "axis", "rays", "combined", "wide", "relative", "adaptive")


def basis(poses):
    """Rows are the predicted equipment direction and its perpendicular."""
    _, u, _ = look.geometry(poses, 1)
    return np.stack((u, np.column_stack((-u[:, 1], u[:, 0]))), axis=1)


def project(v, axes):
    return np.einsum("nij,nj->ni", axes, v)


def rings(image, center, axes):
    """Sample pixel-centered alpha by bilinear interpolation with transparent padding."""
    if image.height != image.width:
        raise ValueError("Expected square input")
    phase = np.arange(32) * np.pi / 16
    rays = np.column_stack((np.cos(phase), np.sin(phase))) @ axes
    xy = center + np.asarray(RADII)[:, None, None] * image.width * rays - 0.5
    lower = np.floor(xy).astype(int)
    weights = xy - lower
    alpha = np.asarray(image.getchannel("A"))
    values = np.zeros(xy.shape[:2])
    for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x, y = (lower + [dx, dy]).transpose(2, 0, 1)
        valid = (x >= 0) & (x < image.width) & (y >= 0) & (y < image.height)
        factor = (1 - np.abs(weights - [dx, dy])).prod(axis=2)
        values[valid] += factor[valid] * alpha[y[valid], x[valid]] / 255
    return values


def describe(f, b, fused, images, risk, grip, axis):
    size = images[0].width
    _, features, _, xy = gate.describe(f, b, fused, images, risk, grip, axis)
    axes = basis(fused)
    rings_by_frame = np.stack([rings(im, p[:2], a) for im, p, a in zip(images, fused, axes, strict=True)])
    # Subtract each ring's mean so that new features encode angular structure only.
    detail = (rings_by_frame - rings_by_frame.mean(axis=2, keepdims=True)) / np.sqrt(32)
    near = detail[:, :3].reshape(len(f), -1)
    wide = detail.reshape(len(f), -1)
    geometry = gate.motion(features)

    # Replace absolute positions and screen directions with offsets in the fitted frame.
    unit_ref = np.broadcast_to(axis / np.linalg.norm(axis), xy.shape)
    local = [
        project(xy - np.asarray(grip) / size, axes) / 0.16,
        project(unit_ref, axes),
        geometry[:, 4:7],
        project((f[:, :2] + b[:, :2]) / 2 - fused[:, :2], axes) / (size * 0.012),
        np.abs(project(f[:, :2] - b[:, :2], axes)) / (size * 0.02),
        np.asarray(risk),
        rings_by_frame[:, :3].mean(axis=2),
        wide,
    ]
    for lag in (1, 2, 3):
        time = np.arange(len(f))
        lo, hi = np.maximum(0, time - lag), np.minimum(len(f) - 1, time + lag)
        local.extend(
            [
                project(xy[hi] + xy[lo] - 2 * xy, axes) * 4,
                np.abs(project(xy[hi] - xy[lo], axes)) * 4,
                project(axes[lo, 0] + axes[hi, 0], axes) * 0.5,
            ]
        )
    return dict(base=xy, axes=axes, geometry=geometry, near=near, wide=wide, relative=np.column_stack(local))


def design(inputs, method):
    if method in ("geometry", "axis"):
        return inputs["geometry"]
    if method == "relative":
        return inputs["relative"]
    if method in ("rays", "combined", "wide"):
        return np.column_stack((inputs["geometry"], inputs["wide" if method == "wide" else "near"]))
    raise ValueError(method)


def train(inputs, target):
    delta = target - inputs["base"]
    local = project(delta, inputs["axes"])
    return {
        method: ridge.train(design(inputs, method), delta if method in ("geometry", "rays") else local)
        for method in METHODS[1:]
        if method != "adaptive"
    }


def confidence(train, test):
    """Fraction of unit kernel variance explained at each query, including ridge regularization."""
    gram = ridge.kernel(train, train)
    gram.diagonal().add_(ridge.RIDGE)
    k = ridge.kernel(torch.as_tensor(test, dtype=train.dtype), train)
    weights = torch.linalg.solve_triangular(torch.linalg.cholesky(gram), k.T, upper=False)
    return weights.square().sum(0).clamp(0, 1).numpy()


def predict(models, inputs):
    results = dict(lookahead=inputs["base"])
    for method, model in models.items():
        offset = ridge.predict(model, design(inputs, method))
        if method not in ("geometry", "rays"):
            offset = project(offset, inputs["axes"].transpose(0, 2, 1))
        results[method] = inputs["base"] + offset
    support = confidence(models["relative"]["examples"], inputs["relative"])
    results["adaptive"] = inputs["base"] + support[:, None] * (results["relative"] - inputs["base"])
    return results
