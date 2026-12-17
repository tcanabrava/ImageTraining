"""One-view registration for rigid equipment with a broad face and perpendicular sides."""

import numpy as np
from scipy.spatial.transform import Rotation

from mesh_registration import Boundary, grip_depths
from skeleton_fit import Target


def dominant(normals, area, start):
    """Find a local area-weighted mode, treating both signs as the same plane."""
    axis = start
    for angle in (26, 16, 9, 6):
        dots = normals @ axis
        selected = abs(dots) > np.cos(np.deg2rad(angle))
        if not selected.any():
            return None
        axis = normals[selected].T @ (area[selected] * np.sign(dots[selected]))
        axis /= np.linalg.norm(axis)
    if area[selected].sum() < 0.05 * area.sum():
        return None
    return axis


def camera_scale(side, normal):
    """Depth compression inferred from two planes known to meet at a right angle."""
    if side is None or abs(side[2] * normal[2]) < 0.05:
        return 1.0
    square = -(side[:2] @ normal[:2]) / (side[2] * normal[2])
    if not 0.5**2 <= square <= 2**2:
        return 1.0
    return np.sqrt(square)


def frame(points, faces, axes):
    a, b, c = points[faces].transpose(1, 0, 2)
    raw = np.cross(b - a, c - a)
    area = np.linalg.norm(raw, axis=1)
    valid = area > 1e-10
    normals = raw[valid] / area[valid, None]
    z = dominant(normals, area[valid], axes[2])
    if z is None:
        return None
    y = dominant(normals, area[valid], axes[1])
    return z, camera_scale(y, z)


def orient(points, axes, normal, factor):
    # Stretch vertices along the camera ray and transform normals by the inverse transpose.
    corrected = points / [1, 1, factor]
    z = normal * [1, 1, factor]
    z /= np.linalg.norm(z)
    cross = np.cross(z, axes[2])
    norm = np.linalg.norm(cross)
    if norm > 1e-10:
        corrected = Rotation.from_rotvec(cross * (np.arctan2(norm, z @ axes[2]) / norm)).apply(corrected)
    return corrected @ np.linalg.inv(axes)


def solve(local, surface, target, ref, fallback):
    """Refine screen translation, length, width, thickness and rotation within the face."""
    axes = np.array(ref["axes"])
    origin = np.array(ref["grip"])
    center = (local.max(0) + local.min(0)) / 2
    base = local - center
    pivot = center @ axes
    q = np.zeros(6)
    penalty = np.diag([0.15, 0.15, 18, 8, 4, 50])
    bound = np.array([16, 16, 0.75, 0.85, 1.05, 0.36])
    best = np.inf
    result = fallback
    for i in range(32):
        rotated = Rotation.from_rotvec([0, 0, q[5]]).apply(base)
        scale = np.exp(q[2:5])
        pts = rotated * scale
        xyz = pts @ axes + pivot + np.r_[q[:2], 0.0]
        jac = np.empty((len(xyz), 6, 2))
        jac[:, :2] = np.eye(2)
        jac[:, 2:5] = pts[:, :, None] * axes[:, :2]
        jac[:, 5] = (rotated[:, [1, 0]] * [-scale[0], scale[1]]) @ axes[:2, :2]
        try:
            h, g, err = target.equations(surface, xyz[:, :2] + origin, jac, max(1.0, 6 * 0.86**i))
        except ValueError:
            break
        if err < best:
            hit = grip_depths(xyz, surface.faces)
            if hit is not None:
                result = (xyz - [0, 0, hit[1]]) @ np.linalg.inv(axes)
                best = err
        dq = np.linalg.solve(h + penalty + np.diag(0.005 * h.diagonal()), g + penalty @ q)
        q = np.clip(q - dq / max(1, np.max(abs(dq) / bound) * 4), -bound, bound)
    return result


def correct(initial, aligned, faces, ref, alpha):
    result = dict(free=aligned, plane=aligned, metric=aligned)
    if len(faces) % 2:
        return result
    try:
        surface = Boundary(faces, len(initial))
    except ValueError:
        return result
    target = Target(alpha)
    result["free"] = solve(aligned, surface, target, ref, aligned)
    axes = np.array(ref["axes"])
    xyz = initial @ axes
    info = frame(xyz, faces, axes)
    if info is None:
        return result
    normal, factor = info
    for name, value in [("plane", 1.0), ("metric", factor)]:
        local = orient(xyz, axes, normal, value)
        result[name] = solve(local, surface, target, ref, aligned)
    return result
