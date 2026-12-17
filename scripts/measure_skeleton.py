"""Project two neutral marks onto frozen skeletons and score paired equipment layers."""

import argparse
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch

from measure_consensus import score
from measure_palm_anatomy import fresh
import palm_radial
import palm_gripgate
from refine_palm import two_mark_pose
from report_pause import load
from solve_skeleton import ROOT, source as image_source, alpha, digest, protocol
from train_joint_grip import read

METHODS = ("geometry", "independent", "skeleton", "regularized", "grip_only")


def pose(guide, neutral, grip, axis):
    # Three projected unit vectors with depth expressed in pixels.
    def basis(values):
        lengths = np.linalg.norm(values[1:], axis=1, keepdims=True)
        return values[1:] / lengths

    guide, neutral = np.asarray(guide), np.asarray(neutral)
    adjusted = guide[0, :2] + (np.asarray(grip) - neutral[0, :2])
    unit = guide[1, :2] / np.linalg.norm(guide[1, :2])
    return two_mark_pose(None, adjusted, unit, basis(guide), basis(neutral), axis, True)


def run(replay):
    test = palm_gripgate if replay else palm_radial
    folder = image_source(replay)
    path = ROOT / ("replay-tracks.json" if replay else "tracks.json")
    frozen = read(path)
    if frozen["protocol"] != protocol():
        raise ValueError("Solver or template library changed")
    clips = frozen["clips"]
    cfg = read(test.CONFIG)
    data = fresh(cfg, test.OUTPUT)
    baseline, old, rows = load(test.OUTPUT)
    records = {}
    checked = set()
    for r, ref in data[-1]:
        k = r["folder"]
        frame = k.rsplit("/", 1)[0]
        name, index = frame.rsplit("-", 1)
        t = int(index)
        clip = clips[name]
        if name not in checked:
            directory = folder / Path(name).parent
            inputs = [
                directory / "neutral/base.png",
                *[folder / f"{name}-{j}/base.png" for j in range(cfg["phases"])],
            ]
            if [sha256(alpha(p).tobytes()).hexdigest() for p in inputs] != clip["input_hashes"]:
                raise ValueError("Changed body silhouettes")
            checked.add(name)
        source = ref["parts"][0]
        poses = {"geometry": old["records"][k]["poses"]["geometry"]}
        for method in ("independent", "skeleton", "regularized"):
            poses[method] = pose(
                clip["estimates"][method]["guides"][t],
                clip["neutral"],
                source["origin"][:2],
                source["axes"][0][:2],
            )
        poses["grip_only"] = poses["skeleton"][:2] + poses["geometry"][2:]
        records[k] = dict(poses=poses)
    if checked != set(clips):
        raise ValueError("Unexpected clips")
    dest = ROOT / ("replay" if replay else "fresh-test")
    dest.mkdir(exist_ok=True)
    policy = dict(
        solver=frozen["protocol"],
        tracks=digest(path),
        test_manifest=digest(data[0] / "frames.json"),
        baseline=baseline["prediction_sha256"],
        trial=digest(Path(__file__)),
    )
    results = score(data, test.OUTPUT / "fresh-test", dest, records, policy, methods=METHODS)
    orig = {r["folder"]: r["geometry"] for r in rows}
    if any(r["geometry"] != orig[r["folder"]] for r in results):
        raise ValueError("Geometry baseline changed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(parser.parse_args().replay)
