"""Refit saved tracks in memory before loading the equipment targets."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from functools import lru_cache
import json
from pathlib import Path

from solve_elbow import ROOT, inputs, Surface
from solve_skeleton import alpha, digest
from shoulder_fit import flagged
from joint_refit import fit

SHOULDER = Path("runs/blender-shoulder")
STUDIES = ("shoulder", "reserved", "radial", "gripgate")


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=1)
def surface():
    return Surface()


def tracks(study):
    if study == "shoulder":
        path = SHOULDER / "tracks.json"
        return read(path)["clips"], SHOULDER / "fresh-test/flat", [path]
    path, folder = inputs(study)
    trial = ROOT / f"{study}.json"
    restart = ROOT / f"{study}-shoulder.json"
    clips = read(path)["clips"]
    local = read(trial)["clips"]
    saved = read(restart)
    if saved["policy"]["tracks"] != digest(trial) or saved["policy"]["protocol"]["base"] != digest(path):
        raise ValueError("Different input tracks")
    for name, c in clips.items():
        c["flagged"] = flagged(local[name]["costs"]).tolist()
        c["estimates"]["shoulder"] = saved["clips"][name]
    return clips, folder, [path, trial, restart]


def solve(name, clip, folder, controls, steady=False):
    frames = [alpha(folder / f"{name}-{i}/base.png") for i in range(len(clip["input_hashes"]) - 1)]
    if [sha256(a.tobytes()).hexdigest() for a in frames] != clip["input_hashes"][1:]:
        raise ValueError("Body masks changed")
    fitted = fit(surface(), clip, frames, controls=controls, steady=steady)
    guides = dict(shoulder=clip["estimates"]["shoulder"]["guides"])
    guides["steady" if steady else "joint"] = fitted["guides"]
    guides.update(fitted.get("controls", {}))
    return dict(neutral=clip["neutral"], guides=guides, bridged=fitted["bridged"])


def solve_all(steady=False):
    frozen = {}
    hashes = {}
    with ProcessPoolExecutor(max_workers=5 if steady else 10, mp_context=get_context("spawn")) as pool:
        for study in STUDIES:
            clips, folder, paths = tracks(study)
            hashes.update({str(p): digest(p) for p in paths})
            jobs = {k: pool.submit(solve, k, c, folder, True, steady) for k, c in clips.items()}
            frozen[study] = {k: j.result() for k, j in jobs.items()}
            print(
                study,
                len(jobs),
                "clips",
                sum(bool(c["bridged"]) for c in frozen[study].values()),
                "bridged",
                flush=True,
            )
    return frozen, hashes


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", action="store_true")
    args = parser.parse_args()
    frozen, hashes = solve_all(args.steady)
    from score_joint_refit import run

    run(frozen, hashes, steady=args.steady)
