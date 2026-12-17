"""Orthographic inverse kinematics from alpha masks. No motion manifests or target guides."""

import ctypes
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix

ROOT = Path("runs/blender-skeleton")
PARENTS = (-1, 0, 1, 2, 3, 1, 5, 0, 7, 0, 9)


def edges(faces):
    ab = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    lo, hi = np.sort(ab, axis=1).T
    order = np.lexsort((lo, hi))
    even, odd = order[::2], order[1::2]
    if not np.array_equal(ab[even], ab[odd, ::-1]):
        raise ValueError("Surface must be closed and consistently wound")
    return np.ascontiguousarray(np.column_stack((ab[even], even // 3, odd // 3)), dtype=np.int32)


def project(camera):
    yaw, pitch, scale, x, y = camera
    c, s = np.cos(yaw), np.sin(yaw)
    return scale * np.array([[c, s, 0], [-s * np.sin(pitch), c * np.sin(pitch), -np.cos(pitch)]]), np.array(
        [x, y]
    )


def transforms(points, pose):
    """World-space rotations about rest pivots, composed down the bone hierarchy."""
    q = np.atleast_2d(pose)
    n = len(q)
    pitch, sweep, elbow, twist, lp, ls, le, lean, turn, stride = q.T
    z = np.zeros(n)
    x = np.stack((z, lean, pitch, z, z, lp, z, stride, -abs(stride) * 0.42, -stride, -abs(stride) * 0.33), 1)
    a = np.stack((z, turn, sweep, elbow, z, ls, le, z, z, z, z), 1)
    local = Rotation.from_euler("XZ", np.stack((x, a), 2).reshape(-1, 2)).as_matrix().reshape(n, 11, 3, 3)
    local[:, 4] = Rotation.from_rotvec(twist[:, None] * points[-1]).as_matrix()
    pivots = points[-16:-5]
    delta = pivots - (local @ pivots[:, :, None])[..., 0]
    for i, j in enumerate(PARENTS[1:], 1):
        delta[:, i] = delta[:, j] + (local[:, j] @ delta[:, i, :, None])[..., 0]
        local[:, i] = local[:, j] @ local[:, i]
    return np.concatenate([local, delta[..., None]], axis=-1)


class Surface:
    def __init__(self):
        center = np.load(ROOT / "model/40.npz")
        self.faces = np.ascontiguousarray(center["faces"], dtype=np.int32)
        if (
            self.faces.ndim != 2
            or self.faces.shape[1] != 3
            or self.faces.min() < 0
            or self.faces.max() >= len(center["weights"])
        ):
            raise ValueError("Invalid template triangle indices")
        self.edges = edges(self.faces)
        self.weights = center["weights"]
        self.grid = np.stack([np.load(ROOT / f"model/{i}.npz")["points"] for i in range(81)])
        self.fn = ctypes.CDLL(str(ROOT / "edges.so")).contour
        addr = ctypes.c_void_p
        self.fn.argtypes = [ctypes.c_int, addr, addr, ctypes.c_int, addr, ctypes.c_int, addr, ctypes.c_int]

    def shape(self, params):
        # The four shape parameters range from -1 to 1 in the template grid.
        w = np.ones(1)
        for t in params:
            w = np.kron(w, [max(-t, 0), 1 - abs(t), max(t, 0)])
        ids = np.flatnonzero(w)
        return np.einsum("i,ijk->jk", w[ids], self.grid[ids])

    def contour(self, xy, size):
        xy = np.ascontiguousarray(xy, dtype=np.float64)
        if xy.shape != (len(self.weights), 2) or not np.isfinite(xy).all():
            raise ValueError("Invalid projected mesh")
        out = np.empty((size * 32, 5))
        n = self.fn(
            size,
            xy.ctypes.data,
            self.faces.ctypes.data,
            len(self.faces),
            self.edges.ctypes.data,
            len(self.edges),
            out.ctypes.data,
            len(out),
        )
        if n <= 0:
            raise ValueError("Invalid silhouette")
        a, b = out[:n, :2].T.astype(int)
        t = out[:n, 2:3]
        return xy[a] * (1 - t) + xy[b] * t, out[:n, 3:], a, b, t


class Rig:
    def __init__(self, surface, shape, camera):
        self.surface = surface
        self.points = surface.shape(shape)
        self.matrix, self.offset = project(camera)
        xyz = self.points[:-16]
        self.skin = csr_matrix(
            (surface.weights[:, :, None] * np.column_stack((xyz, np.ones(len(xyz))))[:, None, :]).reshape(
                len(xyz), -1
            )
        )

    def pose(self, q):
        # Finite difference only the eleven small transforms, then skin them together.
        qs = np.vstack((q, q + np.eye(10) * 1e-5))
        tr = transforms(self.points, qs)
        m = (self.matrix @ tr).transpose(0, 2, 1, 3).reshape(len(qs), 2, -1)
        m[1:] = (m[1:] - m[0]) / 1e-5
        uv = (self.skin @ m.reshape(-1, 44).T).reshape(-1, 11, 2)
        return uv[:, 0] + self.offset, uv[:, 1:]

    def guide(self, q):
        tr = transforms(self.points, q)[:, 4]
        palm = self.points[-5:-1]
        world = palm @ tr[:, :, :3].transpose(0, 2, 1)
        world[:, 0] += tr[:, :, 3]
        xy = world @ self.matrix.T
        xy[:, 0] += self.offset
        depth = np.cross(self.matrix[0], self.matrix[1]) / np.linalg.norm(self.matrix[0])
        return np.concatenate([xy, (world @ depth)[..., None]], axis=-1)


def outline(alpha):
    points = []
    for d, im in enumerate([alpha, alpha.T]):
        y, x = np.nonzero(np.diff(im >= 0.5, axis=1))
        lo = im[y, x]
        hi = im[y, x + 1]
        shift = np.where(hi > lo, 1 - lo - hi, lo + hi - 1)
        points.append(np.column_stack((x + 1 + shift, y + 0.5))[:, :: 1 - 2 * d])
    return np.vstack(points)


class Target:
    def __init__(self, alpha):
        self.alpha = np.asarray(alpha, dtype=float) / 255
        if self.alpha.ndim != 2 or len(self.alpha) != self.alpha.shape[1] or not (self.alpha >= 0.5).any():
            raise ValueError("Expected a nonempty square alpha image")
        self.size = len(self.alpha)
        self.xy = outline(self.alpha)
        if len(self.xy) < 3 or np.ptp(self.xy[:, 1]) < 1:
            raise ValueError("Need a visible outline")
        self.tree = cKDTree(self.xy)

    def equations(self, surface, xy, jac, scale):
        p, n, a, b, t = surface.contour(xy, self.size)
        dist, idx = self.tree.query(p)
        # Match both ways so missing limbs also pull the projection out of the torso.
        back, j = cKDTree(p).query(self.xy)
        d = np.r_[dist, back]
        diff = np.vstack((p - self.xy[idx], p[j] - self.xy))
        projected = np.einsum("nik,nk->ni", jac[a], n) * (1 - t) + np.einsum("nik,nk->ni", jac[b], n) * t
        mat = np.vstack((projected, projected[j]))
        residual = (diff * np.vstack((n, n[j]))).sum(1)
        w = 1 / (1 + (d / scale) ** 2)
        return mat.T @ (mat * w[:, None]), mat.T @ (w * residual), np.mean(d)


def calibrate(surface, target):
    size = target.size
    xyz = surface.shape(np.zeros(4))[:-16]
    height = np.ptp(target.xy[:, 1])
    scale = height / np.ptp(xyz[:, 2])
    center = target.xy[:, 1].min() + xyz[:, 2].max() * scale
    best = None
    for yaw in np.linspace(-0.65, 0.65, 11):
        cam = np.array([yaw, -0.08, scale, size / 2, center])
        m, offset = project(cam)
        p = surface.contour(xyz @ m.T + offset, size)[0]
        cost = np.mean(target.tree.query(p)[0]) + np.mean(cKDTree(p).query(target.xy)[0])
        if best is None or cost < best[0]:
            best = cost, cam
    params = np.r_[np.zeros(4), best[1]]
    for i in range(32):

        def draw(x):
            mat, offset = project(x[4:])
            return surface.shape(x[:4])[:-16] @ mat.T + offset

        xy = draw(params)
        jac = np.stack([(draw(params + h) - xy) / 1e-4 for h in np.eye(9) * 1e-4], axis=1)
        H, g, cost = target.equations(surface, xy, jac, max(1.5, 12 - i))
        penalty = np.array([0.3] * 4 + [0] * 5)
        update = np.linalg.solve(H + np.diag(penalty + 0.001), g + params * penalty)
        params -= update * min(1, 0.25 / max(0.001, abs(update[:4]).max()))
        params[:4] = np.clip(params[:4], -1, 1)
    final = draw(params)
    return params, target.equations(surface, final, jac, 1.5)[2]


# Ranges in degrees for the restricted MPFB motion family, including wrist roll.
LOW = np.deg2rad([-100, -90, 0, -55, -100, -90, -110, -35, -65, -55])
HIGH = np.deg2rad([60, 90, 110, 55, 60, 90, 0, 35, 65, 55])


def step(rig, target, q, width):
    xy, jac = rig.pose(q)
    return target.equations(rig.surface, xy, jac, width)


def refine(rig, target, q, steps, width):
    best = (np.inf, q)
    for i in range(steps):
        w = max(1.2, width * 0.83**i)
        H, g, cost = step(rig, target, q, w)
        if cost < best[0]:
            best = cost, q
        d = np.linalg.solve(H + np.diag(0.01 * np.diag(H) + 30), g)
        q = np.clip(q - d / max(1, np.max(np.abs(d)) / 0.25), LOW, HIGH)
    return best


def independent(rig, target):
    # Broad arm attitudes and opposing steps. The solver receives no phase or action name.
    starts = np.deg2rad(
        [
            [0, 0, 25, 0, -10, 0, -25, 0, 0, 15],
            [-45, 40, 35, 0, -25, -20, -35, 0, 10, -15],
            [0, -35, 25, 0, -25, 15, -35, 0, -10, 20],
            [-55, 0, 25, 0, -25, 0, -35, 0, 10, -15],
        ]
    )
    _, q = min((refine(rig, target, v, 16, 30) for v in starts), key=lambda p: p[0])
    cost, q = refine(rig, target, q, 12, 4)
    if cost > 0.15:
        # The opposite depth branch can project to almost the same outline.
        for angles in ([20, -55, 35], [-50, 50, 45], [-20, 0, 40]):
            trial = q.copy()
            trial[:3] = np.deg2rad(angles)
            loss, candidate = refine(rig, target, trial, 18, 14)
            if loss < cost:
                cost, q = loss, candidate
    return cost, q


def trajectory(rig, targets, initial, steps=24, *, regularize=False):
    """Minimize image residuals with a joint acceleration cost over one clip."""
    q = initial.copy()
    n = len(q)
    D = np.diff(np.eye(n), n=2, axis=0)
    if regularize:
        # Restart roll from the reference instead of propagating an edge-on local minimum.
        q[:, 3] = 0
    for i in range(steps):
        scale = max(1.2, 6 * 0.82**i)
        weight = max(5, 1000 * 0.75**i)
        penalty = np.kron(D.T @ D, np.diag([1, 1, 1, 0.2, 1, 1, 1, 1, 1, 1])) * weight
        if regularize:
            # Favour a relaxed wrist when its contour is hidden. Acceleration couples
            # the other joints across brief errors without constraining their resting angle.
            k = np.arange(3, 10 * n, 10)
            penalty += np.kron(D.T @ D, np.eye(10)) * max(120, 2500 * 0.76**i)
            penalty[k, k] += 60
        H = penalty.copy()
        g = penalty @ q.ravel()
        for j, target in enumerate(targets):
            h, r, _ = step(rig, target, q[j], scale)
            k = slice(10 * j, 10 * j + 10)
            H[k, k] += h + np.diag(0.001 * np.diag(h) + 1)
            g[k] += r
        d = np.linalg.solve(H, g).reshape(n, 10)
        q = np.clip(q - d / np.maximum(1, np.max(np.abs(d), axis=1, keepdims=True) / 0.2), LOW, HIGH)
    return q


def solve(surface, reference, frames):
    """Fit one uninterrupted clip. Inputs are alpha arrays, in display order."""
    ref = Target(reference)
    params, error = calibrate(surface, ref)
    rig = Rig(surface, params[:4], params[4:])
    targets = [Target(a) for a in frames]
    if not targets or any(t.size != ref.size for t in targets):
        raise ValueError("Expected a clip matching the reference canvas")
    fits = [independent(rig, t) for t in targets]
    q = np.stack([r[1] for r in fits])
    estimates = {
        "independent": q,
        "skeleton": trajectory(rig, targets, q),
        "regularized": trajectory(rig, targets, q, regularize=True),
    }
    saved = {}
    for name, poses in estimates.items():
        saved[name] = dict(
            angles=poses.tolist(),
            guides=rig.guide(poses).tolist(),
            distances=[float(step(rig, t, p, 2)[2]) for t, p in zip(targets, poses, strict=True)],
        )
    return dict(
        shape=(0.5 + params[:4] * 0.2).tolist(),
        camera=params[4:].tolist(),
        neutral_error=float(error),
        neutral=rig.guide(np.zeros(10))[0].tolist(),
        estimates=saved,
    )
