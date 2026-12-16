"""Measure the value of seeing a wrist emerge, on pairs with identical input prefixes."""

import argparse
from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_consensus import assemble, banks, score
from measure_palm_anatomy import digest, fresh
import measure_restart as study
from measure_temporal_palm import clip_inputs, scale_marks
import palm_lookahead as look
import palm_history as history
import train_wristpair as pair
from train_joint_grip import image, read

METHODS = ("paired", "backward", "equal", "lookahead")
HIDDEN = (*METHODS, "short", "cut")
HORIZONS = ("one", "two", "three")


def protocol():
    return study.protocol() | dict(
        config=read(look.CONFIG),
        history=digest(Path(history.__file__)),
        paired=digest(pair.MODEL),
        fusion=digest(Path(look.__file__)),
        model=digest(look.MODEL),
        comparison=digest(Path(__file__)),
    )


def reveal(a, b):
    if len(a) != len(b) or len(a) != 13:
        raise ValueError("Expected two complete clips")
    for t, (left, right) in enumerate(zip(a, b)):
        if left.getchannel("A").tobytes() != right.getchannel("A").tobytes():
            if t < 7:
                raise ValueError("Entry differs before the wrist branches")
            return t
    return None


def cuts(images, clips, names):
    groups = dict(zip(names, clips, strict=True))
    for name, left in groups.items():
        if not name.endswith("a"):
            continue
        right = groups[name[:-1] + "b"]
        stop = reveal(images[left], images[right])
        if stop is not None and stop > 7:
            yield left, right, stop


@torch.inference_mode()
def run():
    data = assemble(look.OUTPUT, look.CONFIG)
    dest = look.OUTPUT / "fresh-test"
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    extra = {}
    estimate, threshold = study.estimator(hashes, extra)
    models = pair.load_models(extra)
    net = look.load(extra)
    records, hidden = {}, {}
    for ref, paths, grip, axis, clips, entries in clip_inputs(data, dest, "flat"):
        images = [image(p) for p in paths]
        names = [paths[sl.start].parent.name.rsplit("-", 1)[0] for sl in clips]
        # Add each shared prefix once, with its own cuts in the upstream tracker.
        groups = list(cuts(images, clips, names))
        windows = list(clips)
        batch = list(paths)
        for left, _, stop in groups:
            windows.append(slice(len(batch), len(batch) + stop))
            batch.extend(paths[left][:stop])
        pictures = images + [image(p) for p in batch[len(paths) :]]
        direct, risk = estimate(ref, batch, grip, axis, pictures, windows)

        def options(sl):
            f, b, x, _ = look.candidates(direct[sl], pictures[sl], risk[sl], grip, axis, models)
            fused, w = look.predict(net, f, b, x)
            equal = look.blend(f, b, np.full_like(w, 0.5))
            return dict(paired=f, backward=b, equal=equal, lookahead=fused), w

        for sl in clips:
            fits, w = options(sl)
            for t, frame in enumerate(entries[sl]):
                shared = {k: v[t].tolist() for k, v in fits.items()}
                r = float(risk[sl.start + t])
                for key, part in frame:
                    records[key] = dict(
                        poses=scale_marks(part, axis, grip, shared),
                        review_score=r,
                        review=r >= threshold,
                        forward_weights=w[t].tolist(),
                    )
        for (left, right, stop), sl in zip(groups, windows[len(clips) :], strict=True):
            fits, _ = options(sl)
            for t in range(7, stop):
                shared = dict(short=fits["paired"][t].tolist(), cut=fits["lookahead"][t].tolist())
                for side in (left, right):
                    for key, part in entries[side.start + t]:
                        hidden[key] = dict(
                            poses=records[key]["poses"] | scale_marks(part, axis, grip, shared),
                            first_difference=stop,
                        )
        print(ref, len(records), len(hidden), flush=True)
    if not hidden:
        raise ValueError("No matching hidden frames")
    subset = (*data[:-1], [(r, ref) for r, ref in data[-1] if r["folder"] in hidden])
    policy = dict(**protocol(), hashes=hashes | extra)
    directory = look.OUTPUT / "hidden"
    directory.mkdir(exist_ok=True, parents=True)
    # Freeze all poses before opening either set of target masks.
    save_json(dest / "predictions.json", dict(policy=policy, records=records))
    frozen = digest(dest / "predictions.json")
    score(subset, dest, directory, hidden, policy, methods=HIDDEN)
    score(data, dest, dest, records, policy, methods=METHODS)
    if frozen != digest(dest / "predictions.json"):
        raise ValueError("Full predictions changed during scoring")


@torch.inference_mode()
def horizons():
    """Recompute the fits with one, two or three frames from the distinguishing suffix."""
    data = fresh(read(look.CONFIG), look.OUTPUT)
    dest = look.OUTPUT / "horizons"
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    extra = {}
    estimate, _ = study.estimator(hashes, extra)
    models = pair.load_models(extra)
    net = look.load(extra)
    records = {}
    for ref, paths, grip, axis, clips, entries in clip_inputs(data, dest, "flat"):
        names = [paths[sl.start].parent.name.rsplit("-", 1)[0] for sl in clips]
        groups = list(cuts([image(p) for p in paths], clips, names))
        if not groups:
            continue
        for n, method in enumerate(HORIZONS, 1):
            batch, windows = [], []
            for left, right, stop in groups:
                for side in (left, right):
                    prefix = paths[side][: stop + n]
                    sl = slice(len(batch), len(batch) + len(prefix))
                    windows.append((sl, side, stop))
                    batch.extend(prefix)
            images = [image(p) for p in batch]
            direct, risk = estimate(ref, batch, grip, axis, images, [sl for sl, _, _ in windows])
            for sl, side, stop in windows:
                f, b, x, _ = look.candidates(direct[sl], images[sl], risk[sl], grip, axis, models)
                fits, _ = look.predict(net, f, b, x)
                for t in range(7, stop):
                    for key, part in entries[side.start + t]:
                        row = records.setdefault(key, dict(poses={}, first_difference=stop))
                        row["poses"].update(scale_marks(part, axis, grip, {method: fits[t].tolist()}))
        print(ref, len(records), flush=True)
    subset = (*data[:-1], [(r, ref) for r, ref in data[-1] if r["folder"] in records])
    score(subset, dest, dest, records, dict(**protocol(), hashes=hashes | extra), methods=HORIZONS)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", action="store_true")
    if parser.parse_args().horizons:
        horizons()
    else:
        run()
