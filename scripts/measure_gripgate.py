"""Freeze grip-only alternatives on new clips before evaluating any matched exits."""

from pathlib import Path
import numpy as np
import torch

from measure_consensus import assemble, banks, score
from measure_lookahead import protocol as previous
from measure_palm_anatomy import digest
from measure_restart import estimator
from measure_temporal_palm import clip_inputs, scale_marks
import palm_gripgate as gate
import palm_lookahead as look
import train_wristpair as pair
from train_joint_grip import image, read


def protocol():
    return previous() | dict(
        config=read(gate.CONFIG),
        position=digest(gate.MODEL),
        implementation=digest(Path(gate.__file__)),
        trial=digest(Path(__file__)),
    )


@torch.inference_mode()
def run():
    data = assemble(gate.OUTPUT, gate.CONFIG)
    dest = gate.OUTPUT / "fresh-test"
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    extra = {}
    estimate, threshold = estimator(hashes, extra)
    directional = pair.load_models(extra)
    fusion = look.load(extra)
    models = gate.load(extra)
    records = {}
    for ref, paths, grip, axis, clips, entries in clip_inputs(data, dest, "flat"):
        images = [image(p) for p in paths]
        direct, risk = estimate(ref, paths, grip, axis, images, clips)
        for sl in clips:
            f, b, x, _ = look.candidates(direct[sl], images[sl], risk[sl], grip, axis, directional)
            fused, _ = look.predict(fusion, f, b, x)
            inputs = gate.describe(f, b, fused, images[sl], risk[sl], grip, axis)
            fits = {
                k: gate.replace_grip(fused, xy * data[1]) for k, xy in gate.positions(models, inputs).items()
            }
            fits["lookahead"] = fused
            if tuple(fits) != gate.METHODS:
                raise ValueError("Missing position alternative")
            for t, frame in enumerate(entries[sl]):
                shared = {m: v[t].tolist() for m, v in fits.items()}
                r = float(risk[sl.start + t])
                for key, part in frame:
                    records[key] = dict(
                        poses=scale_marks(part, axis, grip, shared),
                        backward_grip=b[t, :2].tolist(),
                        review_score=r,
                        review=r >= threshold,
                    )
        print(ref, len(records), flush=True)
    score(data, dest, dest, records, dict(**protocol(), hashes=hashes | extra), methods=gate.METHODS)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
