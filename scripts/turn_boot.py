"""Fit a pair of boot shells to one drawing and move its pixels with the surface."""

from copy import copy
from itertools import product

import numpy as np
from scipy.ndimage import map_coordinates, distance_transform_edt
from scipy.spatial import cKDTree

from boot_overlap import reference_parts, near_profile
from foot_refinement import refine_clip
from moving_legs import estimate
from project_garment import premult, straight
from project_moving_boots import layers
from turn_pose import oriented_legs, rotations, solve


def normal_field(leg, side):
    a, b, c = leg.xyz[leg.faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    out = np.zeros_like(leg.xyz)
    for indices in leg.faces.T:
        np.add.at(out, indices, normal)
    # The mirrored triangle winding is reversed.
    return (1 - 2 * side) * out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-10)


def shape(leg, normal, side, params):
    cut, thickness, outward = params
    faces = leg.faces[leg.xyz[leg.faces, 2].mean(1) < cut]
    xyz = leg.xyz + normal * thickness
    xyz[:, 0] += outward * (1 - 2 * side)
    return leg.prepare(xyz), faces


def surface(leg, mesh, angles, translation):
    basis, faces = mesh
    proxy = copy(leg)
    proxy.basis = basis
    xy = proxy.project(angles[None])[0] + translation
    return xy[0], leg.draw(xy, faces, 3)[0]


def fit_shell(legs, alpha):
    """Estimate shaft height, clearance and spacing from neutral alpha alone."""
    rows = np.flatnonzero(alpha.max(1) >= 0.5)
    if not len(rows):
        raise ValueError("Empty boot artwork")
    z = legs[0].rest[2, 2] + (np.mean([l.q[2, 1] for l in legs]) - rows[0]) / np.linalg.norm(legs[0].proj[0])
    cuts = np.clip(z + np.arange(-0.055, 0.046, 0.02), 0.09, 0.45)
    normals = [normal_field(leg, i) for i, leg in enumerate(legs)]
    best = None
    for params in product(cuts, np.arange(0.01, 0.05, 0.01), [0.02, 0.04, 0.06]):
        meshes = [shape(leg, normals[i], i, params) for i, leg in enumerate(legs)]
        images = [surface(leg, m, np.zeros(4), 0) for leg, m in zip(legs, meshes)]
        err = np.square(np.maximum(images[0][1], images[1][1]) - alpha).sum()
        if best is None or err < best[0]:
            best = (err, meshes, [image[0] for image in images])
    return best[1:]


def transport(part, mesh, neutral, pose, mask, weight):
    """Interpolate surface displacements at output pixels and transfer the reference colors."""
    ids = np.unique(mesh[1])
    points = pose[ids]
    low = np.maximum((points.min(0) - 4).astype(int), 0)
    high = np.minimum((points.max(0) + 5).astype(int), 96)
    y, x = np.mgrid[low[1] : high[1], low[0] : high[0]]
    grid = np.stack([x, y], axis=-1).reshape(-1, 2) + 0.5
    dist, ix = cKDTree(points).query(grid, k=min(len(points), 48))
    w = np.exp(-(dist**2) / 4)
    displacement = ((neutral[ids] - points)[ix] * w[..., None]).sum(1) / np.maximum(
        w.sum(1, keepdims=True), 1e-10
    )
    coords = (grid + displacement - 0.5)[:, ::-1].T
    values = np.stack(
        [map_coordinates(c, coords, order=1, mode="grid-constant") for c in part.transpose(2, 0, 1)], axis=-1
    )
    if weight:
        # A newly exposed sample has no measured texture. Extend its nearest visible color.
        valid = part[..., 3] >= 0.1
        if valid.any():
            nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
            filled = part[tuple(nearest)]
            rgb = filled[..., :3] / filled[..., 3:]
            extra = np.stack(
                [map_coordinates(c, coords, order=1, mode="nearest") for c in rgb.transpose(2, 0, 1)], axis=-1
            )
            values = (1 - weight) * values + weight * mask[y, x].reshape(-1, 1) * np.column_stack(
                (extra, np.ones(len(extra)))
            )
    result = np.zeros_like(part)
    result[y, x] = values.reshape(*y.shape, 4)
    return result


def predict(template, body, draw, q, source, targets, artwork, *, refine_feet=False, coverage=None):
    """Return all ablations. The fitted pose is shared by all designs."""
    if (
        targets.ndim != 3
        or not len(targets)
        or targets.shape[1:] != (96, 96)
        or source.shape != (96, 96)
        or source.max() < 0.5
        or np.any(targets.max((1, 2)) < 0.5)
    ):
        raise ValueError("Expected nonempty 96 x 96 body tiles")
    if any(art.shape != (96, 96, 4) or art[..., 3].max() < 0.5 for art in artwork.values()):
        raise ValueError("Expected nonempty 96 x 96 boot tiles")
    if q.shape != (18, 2) or not np.isfinite(q).all() or not ((q[8:10, 1] > 13) & (q[8:10, 1] < 87)).all():
        raise ValueError("Invalid neutral hip landmarks")
    yaw, frames = solve(template, body, draw, q, source, targets)
    results = {}
    if not yaw.any():
        poses = estimate(template, draw, q, source, targets)["refined"]
        for name, art in artwork.items():
            output = list(layers(art, q, poses))
            results[name] = dict(joints=output, flow=output, combined=output)
        return yaw, poses, results
    if refine_feet:
        frames = refine_clip(frames, targets)
    results = transfer_frames(template, draw, q, frames, artwork)
    if coverage is not None:
        rest = oriented_legs(template, draw, q, rotations(template, q, [0])[0])
        for name, art in artwork.items():
            results[name]["coverage"] = coverage(rest, frames, art[..., 3])
    return yaw, np.stack([f[-1] for f in frames]), results


def transfer_frames(template, draw, q, frames, artwork):
    results = {}
    rest = oriented_legs(template, draw, q, rotations(template, q, [0])[0])
    poses = np.stack([f[-1] for f in frames])
    for name, art in artwork.items():
        meshes, neutral = fit_shell(rest, art[..., 3])
        parts = reference_parts(art, q)
        output = dict(joints=list(layers(art, q, poses)), flow=[], combined=[])
        for legs, delta, angles, _ in frames:
            masks = [surface(l, m, a, delta) for l, m, a in zip(legs, meshes, angles)]
            for method, weight in (("flow", 0), ("combined", 0.25 if near_profile(q) else 0)):
                if method == "combined" and not weight:
                    output[method].append(output["flow"][-1])
                    continue
                tiles = [
                    transport(parts[i], meshes[i], neutral[i], xy, mask, weight)
                    for i, (xy, mask) in enumerate(masks)
                ]
                merged = np.where(tiles[0][..., 3:] >= tiles[1][..., 3:], *tiles)
                output[method].append(straight(merged))
        results[name] = output
    return results


def blend(original, surface):
    """Combine two transfers of the same single reference in premultiplied RGBA."""
    return straight(0.4 * premult(original) + 0.6 * premult(surface))
