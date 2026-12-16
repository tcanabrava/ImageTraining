"""Compare direct, one-sided and two-sided motion estimates on new timing patterns."""

from pathlib import Path
import torch

import bidirectional_palm as motion
from measure_palm_anatomy import digest
from measure_pause import slow_steps
from measure_residual import evaluate
import palm_context as ctx
import palm_residual as prior
from train_joint_grip import read

METHODS = ("context", "pause", "direct", "forward", "bidirectional")


def variants(context, direct, images, slices):
    return dict(
        context=context,
        pause=slow_steps(context, images, slices),
        direct=direct,
        forward=motion.repair(direct, images, slices, forward=True),
        bidirectional=motion.repair(direct, images, slices),
    )


def protocol():
    return dict(
        config=read(motion.CONFIG),
        context=digest(ctx.MODEL),
        rule=digest(Path(motion.__file__)),
        comparison=digest(Path(__file__)),
    )


def run():
    hashes = {}
    model = ctx.load(hashes)

    def estimate(blended, images, grip, axis):
        changes = ctx.predict(model, ctx.describe(blended, images, grip, axis))
        yield "context", prior.correct(blended, changes, images[0].width)

    def compare(routed, direct, images, slices):
        return variants(routed["context"], direct["context"], images, slices)

    evaluate(motion.OUTPUT, motion.CONFIG, METHODS, protocol(), hashes, estimate, temporal=compare)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
