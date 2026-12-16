"""Test whether a brief slowdown can be detected from the area of silhouette change."""

from pathlib import Path

import numpy as np
from PIL import ImageChops
import torch

from measure_residual import evaluate
from measure_palm_anatomy import digest
import palm_context as ctx
import palm_residual as prior
from train_joint_grip import read

OUTPUT = Path("runs/blender-palm-pause")
CONFIG = Path("configs/blender-palm-pause.json")
METHODS = ("context", "direct", "pause")


def distance(a, b):
    return float(np.asarray(ImageChops.difference(a, b)).sum()) / 255


def slow_steps(poses, images, clips):
    """Continue a smooth trajectory through one unusually short silhouette step."""
    base = np.array(poses, dtype=float)
    corrected = base.copy()
    alpha = [im.getchannel("A") for im in images]
    size = images[0].width
    for sl in clips:
        indices = np.arange(len(base))[sl]
        start = 0
        for t in range(3, len(indices)):
            if t < start:
                continue
            h, i, j, k = indices[t - 3 : t + 1]
            v, w = np.diff(base[[h, i, j], :2], axis=0)
            a, b = np.linalg.norm(v), np.linalg.norm(w)
            if min(a, b) < 0.022 * size or v @ w < 0.6 * a * b:
                continue
            # A large predicted jump with little change in alpha suggests a tracking failure.
            change = distance(alpha[j], alpha[k])
            normal = (distance(alpha[h], alpha[i]) + distance(alpha[i], alpha[j])) / 2
            if normal < 1 or change > 0.35 * normal:
                continue
            ratio = change / normal
            if np.linalg.norm(base[k, :2] - base[j, :2]) < max(0.02 * size, 1.45 * ratio * b):
                continue
            # Retracing an earlier step brings the silhouette closer to the preceding frame.
            if distance(alpha[i], alpha[k]) < distance(alpha[i], alpha[j]):
                ratio = -ratio
            corrected[k] = base[j]
            corrected[k, :2] += ratio * w
            old, now = base[[i, j], 2:4]
            turn = np.arctan2(old[0] * now[1] - old[1] * now[0], old @ now)
            if abs(turn) < 0.8:
                c, s = np.cos(ratio * turn), np.sin(ratio * turn)
                corrected[k, 2:4] = np.array([[c, -s], [s, c]]) @ now
            start = t + 3
    return corrected


def run():
    hashes = {}
    model = ctx.load(hashes)

    def variants(blended, images, grip, axis):
        changes = ctx.predict(model, ctx.describe(blended, images, grip, axis))
        yield "context", prior.correct(blended, changes, images[0].width)

    def compare(routed, direct, images, slices):
        return dict(
            context=routed["context"],
            direct=direct["context"],
            pause=slow_steps(routed["context"], images, slices),
        )

    meta = dict(config=read(CONFIG), context=hashes[str(ctx.MODEL)], rule=digest(Path(__file__)))
    evaluate(OUTPUT, CONFIG, METHODS, meta, hashes, variants, temporal=compare)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
