"""Reject pace corrections that move beyond every nearby direct estimate."""

from pathlib import Path

import numpy as np
import torch

from measure_palm_anatomy import digest
import measure_pace as trial
from measure_residual import evaluate
import palm_context as ctx
import palm_pace as pace
import palm_residual as prior
from train_joint_grip import read

CONFIG = Path("configs/blender-palm-bounded.json")
OUTPUT = Path("runs/blender-palm-bounded")
METHODS = (*trial.METHODS, "bounded")


def bounded(direct, repaired, proposed, slices):
    """Require a neighbor within two frames to support the full projected shift."""
    result = repaired.copy()
    for sl in slices:
        grips = direct[sl, :2]
        for t in np.flatnonzero(np.any(proposed[sl] != repaired[sl], axis=1)):
            shift = proposed[sl][t, :2] - grips[t]
            offsets = grips[max(0, t - 2) : t + 3] - grips[t]
            if np.max(offsets @ shift) >= shift @ shift:
                result[sl][t] = proposed[sl][t]
    return result


def protocol():
    return {**trial.protocol(), "config": read(CONFIG), "guard": digest(Path(__file__))}


def run():
    hashes = {}
    model = ctx.load(hashes)

    def estimate(blended, images, grip, axis):
        changes = ctx.predict(model, ctx.describe(blended, images, grip, axis))
        yield "context", prior.correct(blended, changes, images[0].width)

    def compare(routed, direct, images, slices):
        poses = direct["context"]
        options = trial.variants(routed["context"], poses, images, slices)
        options["pace"] = pace.adapt(poses, images, slices)
        options["bounded"] = bounded(poses, options["bidirectional"], options["pace"], slices)
        return options

    evaluate(OUTPUT, CONFIG, METHODS, protocol(), hashes, estimate, temporal=compare)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
