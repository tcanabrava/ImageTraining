"""Handle runs of short steps using the pace just before a slowdown or after a restart."""

import numpy as np
from bidirectional_palm import repair, travel


def continue_run(poses, positions, size):
    """Propose corrections only at a transition from two large steps to two short ones."""
    for start in range(2, len(poses) - 2):
        section = slice(start - 2, start + 3)
        steps = np.diff(positions[section])
        if not (np.all(steps > 0) or np.all(steps < 0)):
            continue
        steps = np.abs(steps)
        normal = steps[:2].mean()
        if normal < 1 or min(steps[:2]) < 0.6 * normal or max(steps[2:]) > 0.4 * normal:
            continue
        v, w = np.diff(poses[start - 2 : start + 1, :2], axis=0)
        a, b = np.linalg.norm(v), np.linalg.norm(w)
        if min(a, b) < 0.022 * size or v @ w < 0.65 * a * b:
            continue
        old, now = poses[start - 1 : start + 1, 2:4]
        turn = np.arctan2(old[0] * now[1] - old[1] * now[0], old @ now)
        if abs(turn) > 0.7:
            continue
        for offset in (1, 2):
            t = start + offset
            ratio = steps[2 : 2 + offset].sum() / normal
            observed = poses[t, :2] - poses[start, :2]
            gap = np.linalg.norm(observed - ratio * w)
            if not 0.022 * size < gap < 0.085 * size:
                continue
            changed = poses[start].copy()
            changed[:2] += ratio * w
            c, s = np.cos(ratio * turn), np.sin(ratio * turn)
            changed[2:4] = np.array([[c, -s], [s, c]]) @ now
            yield t, changed


def adapt(poses, images, clips):
    base = np.array(poses, dtype=float)
    corrected = repair(base, images, clips)
    for sl in clips:
        block = base[sl]
        if len(block) < 5:
            continue
        positions = travel(images[sl])
        proposals = {}
        for stride in (1, -1):
            order = np.arange(len(block))[::stride]
            for t, p in continue_run(block[::stride], positions[::stride], images[0].width):
                proposals.setdefault(order[t], []).append(p)
        for t, values in proposals.items():
            if len(values) == 1 and np.array_equal(corrected[sl][t], block[t]):
                corrected[sl][t] = values[0]
    return corrected
