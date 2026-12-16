"""Test limiting the travel of a slowdown correction instead of discarding it."""

from pathlib import Path
import torch

from measure_consensus import assemble, banks, score
from measure_palm_anatomy import digest
import measure_restart as study
from measure_temporal_palm import clip_inputs, scale_marks
from palm_coast import coast
from train_joint_grip import image, read

CONFIG = Path("configs/blender-palm-cap.json")
OUTPUT = Path("runs/blender-palm-cap")
METHODS = ("bounded", "coast", "cap")


def protocol():
    return {**study.protocol(), "config": read(CONFIG), "cap_test": digest(Path(__file__))}


@torch.inference_mode()
def run():
    data = assemble(OUTPUT, CONFIG)
    dest = OUTPUT / "fresh-test"
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    extra = {}
    estimate, threshold = study.estimator(hashes, extra)
    records = {}
    for reference, paths, grip, axis, clips, entries in clip_inputs(data, dest, "flat"):
        images = [image(p) for p in paths]
        direct, risks = estimate(reference, paths, grip, axis, images, clips)
        for sl in clips:
            poses, frames, risk = direct[sl], images[sl], risks[sl]
            base = study.bounded(poses, frames)
            fits = dict(
                bounded=base,
                coast=coast(poses, base, frames, risk, [slice(None)]),
                cap=coast(poses, base, frames, risk, [slice(None)], cap=True),
            )
            for t, frame in enumerate(entries[sl]):
                shared = {k: v[t].tolist() for k, v in fits.items()}
                for key, part in frame:
                    records[key] = dict(
                        poses=scale_marks(part, axis, grip, shared),
                        review_score=float(risk[t]),
                        review=bool(risk[t] >= threshold),
                    )
        print(reference, len(records), flush=True)
    score(data, dest, dest, records, dict(**protocol(), hashes=hashes | extra), methods=METHODS)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
