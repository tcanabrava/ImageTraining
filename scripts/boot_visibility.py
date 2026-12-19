"""Fit and depth-test boot shells against the two bare legs."""

from copy import copy
import ctypes
import subprocess
from itertools import product

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from turn_boot import fit_shell, normal_field, shape


def painter(path):
    """Use the project's textured triangle rasterizer with black legs and white boots."""
    fn = ctypes.CDLL(str(path)).project_weapon
    a, i = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [a, a, i, a, i, i, a, i, i, i]
    fn.restype = None
    rgb = np.array([[[0, 0, 0], [255, 255, 255]]], np.uint8)

    def draw(chunks):
        n = 0
        vertices = []
        indices = []
        for xyz, faces, label in chunks:
            if not len(faces) or faces.min() < 0 or faces.max() >= len(xyz):
                raise ValueError("Invalid depth mesh")
            vertices.append(np.column_stack((xyz, np.full(len(xyz), label + 0.5), np.zeros(len(xyz)))))
            indices.append(faces + n)
            n += len(xyz)
        vertices = np.ascontiguousarray(np.concatenate(vertices), float)
        indices = np.ascontiguousarray(np.concatenate(indices), np.int32)
        if (
            vertices.shape[1] != 5
            or indices.ndim != 2
            or indices.shape[1] != 3
            or not np.isfinite(vertices).all()
            or np.max(np.abs(vertices)) > 1e6
        ):
            raise ValueError("Invalid depth projection")
        out = np.zeros((96, 96, 4), np.uint8)
        fn(
            vertices.ctypes.data,
            indices.ctypes.data,
            len(indices),
            rgb.ctypes.data,
            2,
            1,
            out.ctypes.data,
            96,
            96,
            3,
        )
        return out[:, :, 0].astype(float) * out[:, :, 3] / 255**2

    return draw


def coords(leg, angle, delta, mesh=None):
    """Screen x, y and distance along the viewing direction in pixel units."""
    proj = copy(leg)
    if mesh is not None:
        proj.basis = mesh[0]
    xy = proj.project(angle[None])[0][0] + delta
    forward = np.cross(leg.proj[0], leg.proj[1]) / np.linalg.norm(leg.proj[0])
    proj.proj = np.stack([forward, leg.proj[1]])
    proj.q = leg.rest @ proj.proj.T
    z = proj.project(angle[None])[0][0, :, 0]
    return np.column_stack((xy, z)), mesh[1] if mesh else leg.faces


def bare(legs, angles, delta):
    return [(*coords(l, a, delta), 0) for l, a in zip(legs, angles, strict=True)]


def visible(legs, angles, delta, meshes, paint, body):
    pair = [(*coords(l, a, delta, m), 1) for l, a, m in zip(legs, angles, meshes, strict=True)]
    return paint(body + pair)


def fit(legs, alpha, paint):
    """Score only the neutral image. Test an additional heel-to-toe translation."""
    rows = np.flatnonzero(alpha.max(1) >= 0.5)
    if not len(rows):
        raise ValueError("Empty boot artwork")
    z = legs[0].rest[2, 2] + (np.mean([l.q[2, 1] for l in legs]) - rows[0]) / np.linalg.norm(legs[0].proj[0])
    cuts = np.clip(z + np.arange(-0.055, 0.046, 0.02), 0.09, 0.45)
    normals = [normal_field(leg, i) for i, leg in enumerate(legs)]
    angles = np.zeros((2, 4))
    body = bare(legs, angles, 0)
    best = {}
    for shift in (0, -0.02, 0.02):
        moved = [copy(leg) for leg in legs]
        for leg in moved:
            leg.xyz = leg.xyz + [0, shift, 0]
        for pars in product(cuts, [0.01, 0.02, 0.03, 0.04], [0.02, 0.04, 0.06]):
            meshes = [shape(l, normals[i], i, pars) for i, l in enumerate(moved)]
            cover = visible(legs, angles, 0, meshes, paint, body)
            err = ((cover - alpha) ** 2).sum()
            for k in (("depth_fit", "depth_shift") if shift == 0 else ("depth_shift",)):
                if k not in best or err < best[k][0]:
                    best[k] = (err, meshes)
    return {k: v[1] for k, v in best.items()}


def build(root):
    subprocess.run(
        ["g++", "-O3", "-shared", "-fPIC", "scripts/weapon_raster.cpp", "-o", root / "depth.so"], check=True
    )


def coverage(rest, frames, alpha, paint, *, controls=False):
    """Estimate the visible fraction of each pixel using the reference and fitted pose only."""
    meshes = fit(rest, alpha, paint)
    if controls:
        meshes["depth"] = fit_shell(rest, alpha)[0]
    else:
        meshes = {"depth_shift": meshes["depth_shift"]}
    bodies = [bare(l, a, d) for l, d, a, _ in frames]
    return {
        key: np.stack(
            [visible(l, a, d, mesh, paint, b) for (l, d, a, _), b in zip(frames, bodies, strict=True)]
        )
        for key, mesh in meshes.items()
    }


def composite(image, coverage):
    """Keep the original RGB, extending the nearest color where the shell adds support."""
    rgba = np.array(image)
    alpha = rgba[..., 3] / 255.0
    missing = alpha == 0
    if missing.all():
        return image
    if missing.any():
        ids = distance_transform_edt(missing, return_distances=False, return_indices=True)
        rgba[missing, :3] = rgba[tuple(ids)][missing, :3]
    rgba[..., 3] = np.floor(255 * 0.5 * (coverage + alpha) + 0.5).astype(np.uint8)
    rgba[rgba[..., 3] == 0] = 0
    return Image.fromarray(rgba)
