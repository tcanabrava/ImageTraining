"""Align a rigid candidate mesh using only the neutral cutout and grip."""

import ctypes
import numpy as np
from scipy.spatial.transform import Rotation

import skeleton_fit as fit


def grip_depths(xyz, faces):
    """Compare the whole depth envelope with the thickest interval at the grip."""
    a, b, c = xyz[faces].transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    valid = abs(det) > 1e-10
    s = np.divide(
        a[:, 1] * v[:, 0] - a[:, 0] * v[:, 1], det, where=valid, out=np.zeros_like(det, dtype=float)
    )
    t = np.divide(
        a[:, 0] * u[:, 1] - a[:, 1] * u[:, 0], det, where=valid, out=np.zeros_like(det, dtype=float)
    )
    hit = valid & (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)
    z = (a[:, 2] + s * u[:, 2] + t * v[:, 2])[hit]
    z.sort()
    # Coalesce duplicate hits on shared triangle edges before pairing entry and exit.
    z = z[np.r_[True, np.diff(z) > 1e-6]] if z.size else z
    if len(z) < 2:
        return None
    envelope = (z[0] + z[-1]) / 2
    if len(z) % 2:
        return envelope, envelope
    starts, ends = z[::2], z[1::2]
    i = np.argmax(ends - starts)
    return envelope, (starts[i] + ends[i]) / 2


class Boundary:
    contour = fit.Surface.contour

    def __init__(self, faces, count):
        self.faces = np.ascontiguousarray(faces, dtype=np.int32)
        self.edges = fit.edges(self.faces)
        self.weights = range(count)
        self.fn = ctypes.CDLL(str(fit.ROOT / "edges.so")).contour
        addr = ctypes.c_void_p
        self.fn.argtypes = [ctypes.c_int, addr, addr, ctypes.c_int, addr, ctypes.c_int, addr, ctypes.c_int]


def align(xyz, faces, origin, alpha):
    """Bidirectional outline fit with a similarity transform and small camera rotations."""
    target = fit.Target(alpha)
    if len(faces) % 2:
        return xyz
    try:
        surface = Boundary(faces, len(xyz))
    except ValueError:
        # A clipped or open neural surface may not have oriented edge pairs.
        return xyz
    center = (xyz.max(0) + xyz.min(0)) / 2
    centered = xyz - center
    q = np.zeros(6)
    best = np.inf
    result = xyz
    # Pixel translations, log scale, rotation vector in radians.
    penalty = np.diag([0.3, 0.3, 200, 100, 100, 50])
    bound = np.array([12, 12, 0.32, 0.35, 0.35, 0.35])
    for i in range(24):
        r = Rotation.from_rotvec(q[3:])
        points = r.apply(centered) * np.exp(q[2])
        candidate = points + center + np.r_[q[:2], 0.0]
        jac = np.empty((len(xyz), 6, 2))
        jac[:, :2] = np.eye(2)
        jac[:, 2] = points[:, :2]
        for j, step in enumerate(np.eye(3) * 1e-5):
            moved = Rotation.from_rotvec(q[3:] + step).apply(centered) * np.exp(q[2])
            jac[:, j + 3] = (moved[:, :2] - points[:, :2]) / 1e-5
        try:
            h, g, err = target.equations(surface, candidate[:, :2] + origin, jac, max(1.0, 6 * 0.83**i))
        except ValueError:
            break
        if err < best:
            best, result = err, candidate
        dq = np.linalg.solve(h + penalty + np.diag(0.005 * h.diagonal()), g + penalty @ q)
        q = np.clip(q - dq / max(1, np.max(abs(dq) / bound) * 3), -bound, bound)
    return result


def variants(initial, faces, ref, alpha):
    """Keep the original registration as a control and fallback for a missed ray."""
    axes = np.array(ref["axes"])
    xyz = initial @ axes
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.min() < 0 or faces.max() >= len(xyz):
        raise ValueError("Invalid triangles")
    refined = align(xyz, faces, ref["grip"], alpha)
    inverse = np.linalg.inv(axes)
    hits = grip_depths(xyz, faces)
    ray = initial if hits is None else (xyz - [0, 0, hits[0]]) @ inverse
    segment = initial if hits is None else (xyz - [0, 0, hits[1]]) @ inverse
    hits = grip_depths(refined, faces)
    aligned = segment if hits is None else (refined - [0, 0, hits[1]]) @ inverse
    return dict(ray=ray, segment=segment, aligned=aligned)
