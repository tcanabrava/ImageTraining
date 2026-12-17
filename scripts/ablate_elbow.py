"""Measure both selectors before the shared continuous refinement."""

import argparse
from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_consensus import score
from measure_skeleton import pose
from report_elbow import ROOT, STUDIES, inputs, tracks, audit, trial, digest, read, compare
from skeleton_fit import Rig, Surface

METHODS = ("raw_local", "raw_path")


def raw_guides(surface, base, clip):
    rig = Rig(surface, (np.asarray(base["shape"]) - 0.5) / 0.2, base["camera"])
    candidates = np.asarray(clip["candidates"])
    result = {}
    for m in METHODS:
        idx = clip["choices"][m.removeprefix("raw_")]
        q = np.array(base["estimates"]["regularized"]["angles"])
        q[:, :4] = candidates[np.arange(len(idx)), idx]
        result[m] = rig.guide(q)
    return result


def run(study):
    original = audit(study)
    base, clips = tracks(study)
    surface = Surface()
    dataset = trial.dataset(study)
    records = {}
    guides = {name: raw_guides(surface, base[name], clip) for name, clip in clips.items()}
    for row, ref in dataset[-1]:
        k = row["folder"]
        name, t = k.rsplit("/", 1)[0].rsplit("-", 1)
        p = ref["parts"][0]
        records[k] = dict(
            poses={
                m: pose(v[int(t)], base[name]["neutral"], p["origin"][:2], p["axes"][0][:2])
                for m, v in guides[name].items()
            }
        )
    dest = ROOT / (study + "-raw")
    dest.mkdir(exist_ok=True)
    policy = dict(
        source=original["test"]["prediction_sha256"],
        tracks=original["policy"]["tracks"],
        script=digest(Path(__file__)),
    )
    rows = score(dataset, inputs(study)[1].parent, dest, records, policy, methods=METHODS)
    prev = {r["folder"]: r for r in read(ROOT / study / "frames.json")}
    merged = [prev[r["folder"]] | r for r in rows]
    result = dict(
        policy=policy,
        test=read(dest / "comparison.json"),
        pairs={
            f"{a}_to_{b}": compare(merged, a, b)
            for a, b in (
                ("raw_local", "raw_path"),
                ("raw_path", "path"),
                ("raw_local", "local"),
                ("regularized", "raw_path"),
            )
        },
    )
    save_json(Path(f"docs/benchmarks/blender-elbow-{study}-raw.json"), result)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    run(parser.parse_args().study)
