"""Fit a small solid to one neutral weapon silhouette and two marks.

Coordinates are local to the moving palm, in pixels at the fitted camera scale.
The fitter receives no target frame or design identifier.
"""

import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from skeleton_fit import Surface, Target, edges, ROOT as SKELETON

ROOT = Path("runs/blender-depth")


def basis(guide):
    axes = np.asarray(guide, dtype=float)[1:]
    if axes.shape != (3, 3) or not np.isfinite(axes).all() or np.any(np.linalg.norm(axes, axis=1) < 1e-6):
        raise ValueError("Expected three nonzero 3D palm axes")
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


def loft(stations, transverse=False):
    """Join rectangular cross sections, each with a position, center and two half extents."""
    x, y, r, d = np.asarray(stations).T[:, :, None]
    u = np.broadcast_to(x, (len(x), 4))
    v = y + r * [-1, 1, 1, -1]
    z = d * [-1, -1, 1, 1]
    return np.stack((v, u, -z) if transverse else (u, v, z), axis=-1).reshape(-1, 3)


def triangles(parts):
    faces = []
    a = 0
    for part in parts:
        b = a + len(part) - 4
        faces.extend([(a, a + 2, a + 1), (a, a + 3, a + 2), (b, b + 1, b + 2), (b, b + 2, b + 3)])
        for k in range(a, b, 4):
            for i in range(4):
                u, v = k + i, k + (i + 1) % 4
                faces.extend([(u, v, v + 4), (u, v + 4, u + 4)])
        a = b + 4
    return np.array(faces, dtype=np.int32)


def model(kind, length, diameter, variant):
    """Independent priors for the grasp, blade and fittings. All lengths are fitted."""
    L, D = length, diameter
    if kind == "sword":

        def parts(p):
            handle, guard, span, reach, tip, root, mid, end, lean, curve, blade, grip, trim = p
            return [
                loft([(-handle, 0, grip, grip), (guard, 0, grip, grip)]),
                loft(
                    [
                        (-handle - D * 0.55, 0, 0.42 * D, grip),
                        (-handle, 0, 0.72 * D, grip),
                        (-handle + D * 0.5, 0, 0.5 * D, grip),
                    ]
                ),
                loft([(guard - D, 0, span, trim), (guard, 0, span * 0.85, trim)]),
                loft(
                    [
                        (guard, 0, root, blade),
                        (guard + 0.4 * reach, lean, mid, blade),
                        (guard + 0.8 * reach, curve, end, blade),
                        (guard + reach, tip, 0.05 * D, blade),
                    ]
                ),
            ]

        prior = [
            2.6 * D,
            2 * D,
            3 * D,
            L,
            0,
            variant * D,
            variant * D,
            variant * 0.78 * D,
            0,
            0,
            0.32 * D,
            0.45 * D,
            0.55 * D,
        ]
        spread = [
            0.5 * D,
            0.45 * D,
            0.8 * D,
            0.45 * D,
            1.1 * D,
            0.7 * D,
            0.7 * D,
            0.7 * D,
            0.45 * D,
            0.8 * D,
            0.08 * D,
            0.065 * D,
            0.13 * D,
        ]
        positive = [0, 1, 2, 3, 5, 6, 7, 10, 11, 12]
    elif kind == "axe":

        def parts(p):
            handle, reach, center, grip, trim, blade, span, base, mid, end, shift, tip = p
            pieces = [
                loft([(-handle, 0, grip * 1.1, grip), (reach, 0, grip * 0.95, grip)]),
                loft([(center - 1.3 * D, 0, 1.0 * D, trim), (center + 1.3 * D, 0, 1.0 * D, trim)]),
            ]
            for side in ([1, -1] if variant == 2 else [1]):
                sections = [
                    (0, center, base, blade),
                    (0.52 * span, center, mid, blade),
                    (0.89 * span, center + shift, end, blade),
                    (span, center + tip, 0.63 * end, blade),
                ]
                head = loft(sections, True)
                if side < 0:
                    head[:, 1:] *= -1
                pieces.append(head)
            return pieces

        prior = [
            4 * D,
            L,
            L - 1.5 * D,
            0.44 * D,
            0.62 * D,
            0.33 * D,
            0.31 * L,
            0.7 * D,
            1.45 * D,
            0.145 * L,
            0,
            -0.55 * D,
        ]
        spread = [
            0.7 * D,
            0.5 * D,
            0.5 * D,
            0.065 * D,
            0.12 * D,
            0.07 * D,
            0.1 * L,
            0.4 * D,
            0.7 * D,
            0.07 * L,
            1 * D,
            1 * D,
        ]
        positive = range(10)
    else:
        raise ValueError("Expected a sword or axe")
    return parts, np.array(prior), np.array(spread), list(positive)


class Boundary:
    contour = Surface.contour

    def __init__(self, parts):
        self.faces = triangles(parts)
        self.edges = edges(self.faces)
        self.weights = range(sum(map(len, parts)))
        self.fn = ctypes.CDLL(str(SKELETON / "edges.so")).contour
        addr = ctypes.c_void_p
        self.fn.argtypes = [ctypes.c_int, addr, addr, ctypes.c_int, addr, ctypes.c_int, addr, ctypes.c_int]


def optimize(target, origin, axes, model_spec):
    parts, prior, spread, positive = model_spec
    surface = Boundary(parts(prior))

    def vertices(q):
        return np.vstack(parts(prior + spread * q))

    def project(q):
        return vertices(q) @ axes[:, :2] + origin

    center = np.zeros_like(prior)
    # This model is linear in its dimensions and lateral offsets.
    xy0 = project(center)
    jac = np.stack([project(e) - xy0 for e in np.eye(len(center))], axis=1)
    q = center.copy()
    best = (np.inf, None)
    lower = np.full(len(q), -3.0)
    lower[positive] = np.maximum(-3, -0.75 * prior[positive] / spread[positive])
    for i in range(42):
        xy = project(q)
        h, g, err = target.equations(surface, xy, jac, max(1.1, 9 * 0.89**i))
        penalty = 2.0
        objective = err + 0.002 * (q @ q)
        if objective < best[0]:
            best = objective, q.copy()
        delta = np.linalg.solve(h + np.diag(0.005 * h.diagonal() + penalty), g + penalty * q)
        q = np.clip(q - delta / max(1, np.max(abs(delta)) / 0.65), lower, 3.0)
    return best[0], vertices(best[1]), surface.faces


def reconstruct(art, origin, axis, neutral, kind, *, planar=False):
    """Infer a proxy from the neutral image. A physical grasp diameter anchors the depth prior."""
    axes = basis(neutral)
    long = np.asarray(axis, dtype=float)
    scale = np.linalg.norm(np.asarray(neutral)[1])
    if long.shape != (2,) or not np.isfinite(long).all() or np.linalg.norm(long) < 1e-6:
        raise ValueError("Expected a projected axis mark")
    length = np.linalg.norm(long) / max(np.linalg.norm(axes[0, :2]), 1e-6)
    diameter = 0.03 * scale
    if planar:
        axes[2] = 0
    target = Target(np.array(art.getchannel("A")))
    best = min(
        (
            optimize(target, origin, axes, model(kind, length, diameter, v))
            for v in ((1.0, 1.8) if kind == "sword" else (1, 2))
        ),
        key=lambda v: v[0],
    )
    _, vertices, faces = best
    return dict(vertices=vertices.tolist(), faces=faces.tolist(), cost=float(best[0]))


@lru_cache(maxsize=1)
def rasterizer():
    fn = ctypes.CDLL(str(ROOT / "raster.so")).project_weapon
    a, i = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [a, a, i, a, i, i, a, i, i, i]
    fn.restype = None
    return fn


def texture(art):
    """Extend colors beyond the silhouette so uncovered faces have a defined sample."""
    rgba = np.array(art.convert("RGBA"))
    empty = rgba[:, :, 3] < 128
    if empty.all():
        raise ValueError("No opaque source pixels")
    y, x = distance_transform_edt(empty, return_distances=False, return_indices=True)
    return np.ascontiguousarray(rgba[y, x, :3])


def render(mesh, rgb, origin, neutral, grip, guide, *, flat=False):
    vertices = np.array(mesh["vertices"], dtype=float)
    faces = np.ascontiguousarray(mesh["faces"], dtype=np.int32)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("Invalid mesh")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.flags.c_contiguous:
        raise ValueError("Expected contiguous RGB texture")
    uv = vertices @ basis(neutral)[:, :2] + origin
    if flat:
        vertices[:, 2] = 0
    xyz = vertices @ basis(guide)
    xyz[:, :2] += grip
    if not np.isfinite(xyz).all() or not np.isfinite(uv).all() or max(abs(xyz).max(), abs(uv).max()) > 1e6:
        raise ValueError("Invalid coordinates")
    h, w = rgb.shape[:2]
    result = Image.new("RGBA", (w, h))
    x0, y0 = np.maximum(0, np.floor(xyz[:, :2].min(0)).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(xyz[:, :2].max(0)).astype(int))
    if x0 >= x1 or y0 >= y1:
        return result
    xyz[:, :2] -= [x0, y0]
    points = np.ascontiguousarray(np.column_stack((xyz, uv)), dtype=np.float64)
    out = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    rasterizer()(
        points.ctypes.data,
        faces.ctypes.data,
        len(faces),
        rgb.ctypes.data,
        w,
        h,
        out.ctypes.data,
        x1 - x0,
        y1 - y0,
        3,
    )
    result.paste(Image.fromarray(out), (int(x0), int(y0)))
    return result
