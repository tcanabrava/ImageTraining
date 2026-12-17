"""Reconstruct the two directional tracks, then freeze and score grip refinements."""

import argparse
from pathlib import Path

import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_consensus import assemble, banks, score
from measure_gripgate import protocol
from measure_palm_anatomy import digest, fresh
from measure_restart import estimator
from measure_temporal_palm import clip_inputs, scale_marks
import palm_gripgate as gate
import palm_lookahead as look
import palm_radial as radial
from report_pause import load
from train_joint_grip import image, read
import train_wristpair as pair
import train_palm_radial as training


@torch.inference_mode()
def prepare(replay):
    # The earlier benchmark saved the two positions but only the fused direction.
    # Recover the missing axes from the original flat bodies and verify the replay.
    study = gate if replay else radial
    dest = radial.OUTPUT / ("replay" if replay else "fresh-test")
    dest.mkdir(exist_ok=True, parents=True)
    data = fresh(read(study.CONFIG), study.OUTPUT) if replay else assemble(study.OUTPUT, study.CONFIG)
    previous = load(gate.OUTPUT)[1]["records"] if replay else None
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    extra = {}
    estimate, threshold = estimator(hashes, extra)
    directional = pair.load_models(extra)
    fusion = look.load(extra)
    records = {}
    worst = 0.0
    for ref, paths, grip, axis, clips, entries in clip_inputs(data, dest, "flat"):
        images = [image(p) for p in paths]
        direct, risk = estimate(ref, paths, grip, axis, images, clips)
        for sl in clips:
            f, b, x, _ = look.candidates(direct[sl], images[sl], risk[sl], grip, axis, directional)
            fused, _ = look.predict(fusion, f, b, x)
            for t, frame in enumerate(entries[sl]):
                key = frame[0][0]
                r = float(risk[sl.start + t])
                records[key] = dict(
                    paired=f[t].tolist(),
                    backward=b[t].tolist(),
                    lookahead=fused[t].tolist(),
                    review_score=r,
                    review=r >= threshold,
                )
                if previous:
                    prior = previous[key]
                    original = np.r_[
                        prior["poses"]["lookahead"],
                        prior["poses"]["forward"][:2],
                        prior["backward_grip"],
                        prior["review_score"],
                    ]
                    recovered = np.r_[fused[t], f[t, :2], b[t, :2], r]
                    worst = max(worst, float(np.max(np.abs(original - recovered))))
                    if worst > 0.001:
                        raise ValueError(f"Different upstream estimate for {key}: {worst}")
                    records[key].update(
                        lookahead=prior["poses"]["lookahead"],
                        review_score=prior["review_score"],
                        review=prior["review"],
                    )
                    records[key]["paired"][:2] = prior["poses"]["forward"][:2]
                    records[key]["backward"][:2] = prior["backward_grip"]
        print(ref, len(records), worst, flush=True)
    policy = protocol() | dict(
        config=read(study.CONFIG),
        hashes=hashes | extra,
        max_replay_difference=worst,
        manifest=digest(data[0] / "frames.json"),
    )
    save_json(dest / "tracks.json", dict(policy=policy, records=records))


def run(replay):
    study = gate if replay else radial
    dest = radial.OUTPUT / ("replay" if replay else "fresh-test")
    data = fresh(read(study.CONFIG), study.OUTPUT)
    policy = protocol() | dict(config=read(study.CONFIG), manifest=digest(data[0] / "frames.json"))
    saved = read(dest / "tracks.json")
    if any(saved["policy"][k] != v for k, v in policy.items()):
        raise ValueError("Changed input policy")
    tracks = saved["records"]
    info = read(radial.OUTPUT / "training.json")
    checkpoint = torch.load(radial.MODEL, map_location="cpu", weights_only=True)
    if (
        info.pop("model") != digest(radial.MODEL)
        or info != checkpoint["meta"]
        or any(info[k] != v for k, v in training.protocol().items())
    ):
        raise ValueError("Changed radial models")
    records = {}
    seen = set()
    for _, paths, grip, axis, clips, entries in clip_inputs(data, dest, "studio"):
        for sl in clips:
            keys = [frame[0][0] for frame in entries[sl]]
            seen.update(keys)
            images = [image(dest / "flat" / p.relative_to(data[0])) for p in paths[sl]]
            x = training.features(tracks, keys, images, grip, axis)
            estimates = radial.predict(checkpoint["models"], x)
            if tuple(estimates) != radial.METHODS:
                raise ValueError("Incomplete comparison")
            for t, frame in enumerate(entries[sl]):
                item = tracks[keys[t]]
                pose = item["lookahead"]
                shared = {m: [*(p[t] * data[1]), *pose[2:]] for m, p in estimates.items()}
                shared["lookahead"] = pose
                for key, part in frame:
                    records[key] = dict(
                        poses=scale_marks(part, axis, grip, shared),
                        review=item["review"],
                        review_score=item["review_score"],
                    )
    if seen != set(tracks):
        raise ValueError("Unexpected input tracks")
    if replay:
        original = load(gate.OUTPUT)[1]["records"]
        for k, r in records.items():
            for method in ("lookahead", "geometry"):
                np.testing.assert_allclose(
                    r["poses"][method], original[k]["poses"][method], atol=1e-8, rtol=0
                )
    policy = saved["policy"] | dict(
        training=digest(radial.MODEL), tracks=digest(dest / "tracks.json"), trial=digest(Path(__file__))
    )
    score(data, dest, dest, records, policy, methods=radial.METHODS)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.replay)
    else:
        run(args.replay)
