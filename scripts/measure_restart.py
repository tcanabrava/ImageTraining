"""Cross tracker and postprocessing context on the same seven displayed frames."""

from pathlib import Path

import numpy as np
import torch

from equipment_fitter.data import save_json
from arm_fit import proposals
import bidirectional_palm as motion
import measure_bounded as prior
from measure_consensus import assemble, banks, score
from measure_palm_anatomy import digest
from measure_temporal_palm import clip_inputs, scale_marks
import palm_coast
import palm_consensus as pc
import palm_context as ctx
import palm_pace as pace
from palm_residual import correct
from train_joint_grip import image, read

OUTPUT = Path("runs/blender-palm-restart")
CONFIG = Path("configs/blender-palm-restart.json")
METHODS = (
    "direct_short",
    "direct_long",
    "bounded_short",
    "suffix_only",
    "tracker_only",
    "bounded_long",
    "grip",
    "full_turn",
    "coast",
    "coast_long",
)


def protocol():
    return {
        **prior.protocol(),
        "config": read(CONFIG),
        "diagnostic_limits": {"grip_px": 4, "degrees": 5},
        "coast": digest(Path(palm_coast.__file__)),
        "experiment": digest(Path(__file__)),
        "selection": digest(pc.OUTPUT / "selection.json"),
        "reviewer": digest(pc.OUTPUT / "reviewer.json"),
    }


def bounded(direct, images):
    clips = [slice(None)]
    return prior.bounded(
        direct, motion.repair(direct, images, clips), pace.adapt(direct, images, clips), clips
    )


def compare(short, long, images, risks, long_risks):
    """Short and long are the direct estimates with and without a cut at the prefix boundary."""
    n = len(short)
    if not n < len(long) == len(images):
        raise ValueError("Expected a nonempty continuation")
    prefix = images[:n]
    fixed = np.concatenate((short, long[n:]))
    before = bounded(short, prefix)
    after = bounded(long, images)
    clips = [slice(None)]
    return dict(
        direct_short=short,
        direct_long=long[:n],
        bounded_short=before,
        suffix_only=bounded(fixed, images)[:n],
        tracker_only=bounded(long[:n], prefix),
        bounded_long=after[:n],
        grip=palm_coast.coast(short, before, prefix, risks, clips, turn=0),
        full_turn=palm_coast.coast(short, before, prefix, risks, clips, turn=1),
        coast=palm_coast.coast(short, before, prefix, risks, clips),
        coast_long=palm_coast.coast(long, after, images, long_risks, clips)[:n],
    )


def estimator(hashes, extra):
    """Load the frozen models once, sharing frame computations across conditions."""
    policy, reviewer, models = pc.load_policy()
    model = ctx.load(extra)

    def estimate(reference, paths, grip, axis, images, slices):
        poses, _, _ = proposals(reference, paths, grip, axis, slices, policy["ratio"], hashes)
        p, x = pc.evidence(poses, images, axis, slices)
        blended = pc.predict(p, x, models)["joint"]
        delta = ctx.predict(model, ctx.describe(blended, images, grip, axis))
        if hashes != policy["hashes"]:
            raise ValueError("Changed upstream checkpoints")
        return correct(blended, delta, images[0].width), pc.review_scores(x, reviewer)

    return estimate, reviewer["threshold"]


@torch.inference_mode()
def run():
    data = assemble(OUTPUT, CONFIG)
    dest = OUTPUT / "fresh-test"
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    extra = {}
    estimate, threshold = estimator(hashes, extra)
    cfg = read(CONFIG)
    n = cfg["prefix"]
    records = {}
    continuation = {}
    for reference, paths, grip, axis, clips, entries in clip_inputs(data, dest, "flat"):
        images = [image(p) for p in paths]

        # Both batches use identical per-image computations. The cut isolates all temporal operations.
        split = [
            piece for sl in clips for piece in (slice(sl.start, sl.start + n), slice(sl.start + n, sl.stop))
        ]
        short, risks = estimate(reference, paths, grip, axis, images, split)
        long, long_risks = estimate(reference, paths, grip, axis, images, clips)
        for sl in clips:
            head = slice(sl.start, sl.start + n)
            # Store one shared pose per later body frame to audit its quality after scoring.
            for j in range(head.stop, sl.stop):
                continuation[entries[j][0][0]] = long[j].tolist()
            estimates = compare(short[head], long[sl], images[sl], risks[head], long_risks[sl])
            if tuple(estimates) != METHODS:
                raise ValueError("Changed test conditions")
            for t, frame in enumerate(entries[head]):
                shared = {k: v[t].tolist() for k, v in estimates.items()}
                risk = float(risks[sl.start + t])
                for key, part in frame:
                    records[key] = dict(
                        poses=scale_marks(part, axis, grip, shared),
                        review_score=risk,
                        review=risk >= threshold,
                        long_score=float(long_risks[sl.start + t]),
                    )
        print(reference, len(records), flush=True)
    prefix = [(r, ref) for r, ref in data[-1] if int(r["pose"].split("-")[-1]) < n]
    path = dest / "continuation.json"
    save_json(path, continuation)
    score(
        (*data[:-1], prefix),
        dest,
        dest,
        records,
        dict(**protocol(), hashes=hashes | extra, continuation=digest(path)),
        methods=METHODS,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
