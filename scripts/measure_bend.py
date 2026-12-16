"""Test trajectory checks and learned corrections on new curved and straight paths."""

from pathlib import Path
import numpy as np
import torch

from bidirectional_palm import travel
from measure_consensus import assemble, banks, score
from measure_palm_anatomy import digest
import measure_restart as study
from measure_temporal_palm import clip_inputs, scale_marks
from palm_coast import coast
import palm_history as hist
from palm_residual import correct
from train_joint_grip import image, read

METHODS = ("bounded", "cap", "first", "consistent", "arc", "early", "static", "history", "grip", "direction")


def angle(u, v):
    return np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)


def checks(base, capped, images, risk):
    """Use only the original bounded trajectory to check the capped correction."""
    first, consistent, arc = (capped.copy() for _ in range(3))
    steps = np.diff(travel(images))
    for t in np.flatnonzero((base != capped).any(axis=1)):
        for i in range(t - 1, max(1, t - 4), -1):
            # Recover the approach from the low-risk estimates in this clip.
            if i + 2 >= len(base) or max(risk[i - 1 : i + 1]) > 1.1 or abs(steps[i - 1]) < 1:
                continue
            ratios = steps[i : max(t, i + 2)] / steps[i - 1]
            if not np.all((ratios > 0) & (ratios <= 0.5)):
                continue
            u, v, w = np.diff(base[i - 2 : i + 2, :2], axis=0)
            if min(np.linalg.norm(d) for d in (u, v, w)) < 1:
                break
            before, after = angle(u, v), angle(v, w)
            if abs(after) >= np.deg2rad(10):
                first[t] = base[t]
            if abs(before) >= np.deg2rad(10) and before * after > 0 and risk[i + 1] < 1.35:
                consistent[t] = base[t]
                # For circular motion, successive chord directions turn by the
                # angle swept between their midpoints.
                progress = ratios[: t - i].sum()
                rate = 2 * before / (1 + abs(steps[i - 2] / steps[i - 1]))
                turn = 0.5 * rate * (1 + progress)
                c, s = np.cos(turn), np.sin(turn)
                arc[t] = base[t]
                arc[t, :2] = base[i, :2] + progress * (np.array([[c, -s], [s, c]]) @ v)
            break
    return first, consistent, arc


def protocol():
    return {
        **study.protocol(),
        "config": read(hist.CONFIG),
        "bend": digest(Path(__file__)),
        "history": digest(Path(hist.__file__)),
        "model": digest(hist.MODEL),
    }


def variants(direct, images, risk, grip, axis, models):
    base = study.bounded(direct, images)
    capped = coast(direct, base, images, risk, [slice(None)], cap=True)
    first, consistent, arc = checks(base, capped, images, risk)
    options = dict(bounded=base, cap=capped, first=first, consistent=consistent, arc=arc)
    features = hist.describe(capped, images, grip, axis)
    for name in ("early", "static", "history"):
        changes = hist.predict(models, name, features)
        options[name] = correct(capped, changes, images[0].width)
    for name, part in (("grip", slice(0, 2)), ("direction", slice(2, 4))):
        adjusted = capped.copy()
        adjusted[:, part] = options["history"][:, part]
        options[name] = adjusted
    return options


@torch.inference_mode()
def run():
    data = assemble(hist.OUTPUT, hist.CONFIG)
    dest = hist.OUTPUT / "fresh-test"
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    extra = {}
    estimate, threshold = study.estimator(hashes, extra)
    models = hist.load(extra)
    records = {}
    for reference, paths, grip, axis, clips, entries in clip_inputs(data, dest, "flat"):
        images = [image(p) for p in paths]
        direct, risks = estimate(reference, paths, grip, axis, images, clips)
        for sl in clips:
            fits = variants(direct[sl], images[sl], risks[sl], grip, axis, models)
            if tuple(fits) != METHODS:
                raise ValueError("Incomplete comparison")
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
