"""Separate timing replication on clips containing multiple consecutive slow steps."""

from pathlib import Path
import torch

import bidirectional_palm as motion
import palm_pace as pace
from measure_bidirectional import variants
from measure_palm_anatomy import digest
from measure_residual import evaluate
import palm_context as ctx
import palm_residual as prior
from train_joint_grip import read

CONFIG = Path("configs/blender-palm-pace.json")
OUTPUT = Path("runs/blender-palm-pace")
METHODS = ("context", "pause", "direct", "forward", "bidirectional", "pace")


def protocol():
    return dict(
        config=read(CONFIG),
        context=digest(ctx.MODEL),
        rule=digest(Path(motion.__file__)),
        pace=digest(Path(pace.__file__)),
        comparison=digest(Path(__file__)),
    )


def run():
    hashes = {}
    model = ctx.load(hashes)

    def estimate(blended, images, grip, axis):
        changes = ctx.predict(model, ctx.describe(blended, images, grip, axis))
        yield "context", prior.correct(blended, changes, images[0].width)

    def compare(routed, direct, images, slices):
        estimates = variants(routed["context"], direct["context"], images, slices)
        estimates["pace"] = pace.adapt(direct["context"], images, slices)
        return estimates

    evaluate(OUTPUT, CONFIG, METHODS, protocol(), hashes, estimate, temporal=compare)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
