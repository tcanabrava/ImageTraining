"""Estimate grip and turn through a slowdown from a low-risk approach."""

import numpy as np
from bidirectional_palm import travel


def coast(direct, bounded, images, risk, clips, *, turn=0.5, cap=False):
    """Use at most one preceding stride of silhouette travel, without chaining estimates."""
    direct = np.asarray(direct, dtype=float)
    output = np.array(bounded, dtype=float, copy=True)
    size = images[0].width
    for sl in clips:
        poses = direct[sl]
        scores = np.asarray(risk)[sl]
        if len(poses) < 5:
            continue
        steps = np.diff(travel(images[sl]))
        for anchor in range(2, len(poses) - 2):
            # Two comparable strides before at least two short steps without reversal.
            a, b = steps[anchor - 2 : anchor]
            if abs(b) < 1 or not 0.6 <= a / b <= 1.6:
                continue
            ratios = steps[anchor : anchor + 3] / b
            if np.any(ratios[:2] <= 0) or np.any(ratios[:2] > 0.5):
                continue
            if max(scores[anchor - 1 : anchor + 1]) > 1.1:
                continue
            v, w = np.diff(poses[anchor - 2 : anchor + 1, :2], axis=0)
            x, y = np.linalg.norm(v), np.linalg.norm(w)
            if min(x, y) < 0.022 * size or v @ w < 0.75 * x * y:
                continue
            u, z = poses[anchor - 1 : anchor + 1, 2:4]
            angle = np.arctan2(u[0] * z[1] - u[1] * z[0], u @ z)
            if abs(angle) > 0.7:
                continue
            progress = 0.0
            for t, ratio in enumerate(ratios, anchor + 1):
                progress += ratio
                if cap:
                    progress = min(progress, 1.0)
                if not 0 < ratio <= 0.5 or progress > 1:
                    break
                xy = poses[anchor, :2] + progress * w
                gap = np.linalg.norm(xy - bounded[sl][t, :2]) / size
                if scores[t] < 1.35 or not 0.02 < gap < 0.09:
                    continue
                output[sl][t, :2] = xy
                if turn:
                    c, s = np.cos(turn * progress * angle), np.sin(turn * progress * angle)
                    length = np.linalg.norm(bounded[sl][t, 2:4])
                    output[sl][t, 2:4] = np.array([[c, -s], [s, c]]) @ z * (length / np.linalg.norm(z))
    return output
