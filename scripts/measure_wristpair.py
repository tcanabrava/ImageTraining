"""Measure predictions for opposite wrist turns under otherwise matched motion."""

from pathlib import Path
import torch

from measure_consensus import assemble, banks, score
from measure_palm_anatomy import digest
import measure_restart as study
from measure_temporal_palm import clip_inputs, scale_marks
from palm_coast import coast
import palm_history as hist
from palm_residual import correct
import train_wristpair as pair
from train_joint_grip import image, read

METHODS = ("cap", "history", "broad", "repeat", "paired")


def protocol():
    return {
        **study.protocol(),
        "config": read(pair.CONFIG),
        "history": digest(Path(hist.__file__)),
        "model": digest(hist.MODEL),
        "paired": digest(pair.MODEL),
        "comparison": digest(Path(__file__)),
    }


@torch.inference_mode()
def run():
    cfg = read(pair.CONFIG)
    for k in cfg["motions"]:
        if k.endswith("a"):
            pair.verify_motion(cfg, cfg, k, k[:-1] + "b")
    data = assemble(pair.OUTPUT, pair.CONFIG)
    dest = pair.OUTPUT / "fresh-test"
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    extra = {}
    estimate, threshold = study.estimator(hashes, extra)
    models = hist.load(extra) | pair.load_models(extra)
    records = {}
    for reference, paths, grip, axis, clips, entries in clip_inputs(data, dest, "flat"):
        images = [image(p) for p in paths]
        direct, risks = estimate(reference, paths, grip, axis, images, clips)
        for sl in clips:
            base = study.bounded(direct[sl], images[sl])
            capped = coast(direct[sl], base, images[sl], risks[sl], [slice(None)], cap=True)
            features = hist.describe(capped, images[sl], grip, axis)
            fits = {"cap": capped}
            for name in METHODS[1:]:
                fits[name] = correct(capped, hist.predict(models, name, features), data[1])
            for t, frame in enumerate(entries[sl]):
                shared = {k: v[t].tolist() for k, v in fits.items()}
                risk = float(risks[sl.start + t])
                for key, part in frame:
                    records[key] = dict(
                        poses=scale_marks(part, axis, grip, shared),
                        review_score=risk,
                        review=risk >= threshold,
                    )
        print(reference, len(records), flush=True)
    score(data, dest, dest, records, dict(**protocol(), hashes=hashes | extra), methods=METHODS)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
