"""Recover shared support in an overlapping pair of similar boots."""

import numpy as np
from scipy.ndimage import map_coordinates

from garment_skeleton import skin


def reference_parts(art, q):
    """Retain the original ownership and also allow pixels supported by the other boot."""
    n = len(art)
    yy, xx = np.mgrid[:n, :n]
    xy = np.stack((xx.ravel(), yy.ravel()), axis=1) + 0.5
    left = (skin(xy, q, n, "boots")[:, 10:16:2].sum(1) > 0.5).reshape(n, n)
    result = []
    for i, j, mask in ((12, 13, left), (13, 12, ~left)):
        delta = (q[j] - q[i]) * 1.15
        alpha = art[..., 3]
        other = map_coordinates(alpha, [yy + delta[1], xx + delta[0]], order=1, mode="grid-constant")
        shared = np.minimum(alpha, other)
        weight = np.where(mask, 1, shared / np.where(alpha > 0, alpha, 1))
        result.append(art * weight[..., None])
    return result


def near_profile(q):
    length = np.linalg.norm(q[14:16] - q[12:14], axis=1).mean()
    return abs(q[12, 0] - q[13, 0]) <= length


def transfer(parts, q, p, rotate):
    """Resample each leg independently. Near profile, keep the transverse widths fixed."""
    n = len(parts[0])
    yy, xx = np.mgrid[:n, :n]
    xy = np.stack((xx.ravel(), yy.ravel()), axis=1) + 0.5
    out = []
    for i, art in enumerate(parts, 12):
        offset = xy - p[i]

        def bone(j):
            u, v = p[j] - p[i], q[j] - q[i]
            fraction = (offset @ u / max(1, u @ u))[:, None]
            if not rotate:
                return np.clip(fraction, 0, 1) * (v - u), fraction
            perp = np.array([-u[1], u[0]])
            original = np.array([-v[1], v[0]]) * np.linalg.norm(u) / max(1, np.linalg.norm(v))
            delta = fraction * (v - u) + (offset @ perp / max(1, u @ u))[:, None] * (original - perp)
            return delta, fraction * np.linalg.norm(u)

        shin, t = bone(i - 2)
        foot, r = bone(i + 2)
        if rotate:
            # Crossfade the two inverse maps over four pixels around the ankle.
            k = np.clip((t - r) / 4 + 0.5, 0, 1)
            coords = q[i] + offset + k * shin + (1 - k) * foot
        else:
            coords = q[i] + offset + shin + foot * (1 - np.clip(t, 0, 1))
        grid = (coords - 0.5)[:, ::-1].T.reshape(2, n, n)
        out.append(
            np.stack(
                [map_coordinates(c, grid, order=1, mode="grid-constant") for c in art.transpose(2, 0, 1)],
                axis=-1,
            )
        )
    return np.where(out[0][..., 3:] >= out[1][..., 3:], *out)
