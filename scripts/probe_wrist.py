"""Freeze body-only wrist predictions before reading equipment labels."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

from joint_refit import fit
from probe_joint_refit import STUDIES, alpha, digest, read, surface, tracks

CONTROLS = ("uniform", "pooled", "jerk")


def solve(name, clip, folder, controls=CONTROLS, *, method="adaptive"):
    frames = [alpha(folder / f"{name}-{i}/base.png") for i in range(len(clip["input_hashes"]) - 1)]
    if [sha256(a.tobytes()).hexdigest() for a in frames] != clip["input_hashes"][1:]:
        raise ValueError("Body silhouettes changed")
    result = fit(surface(), clip, frames, method=method, compare=controls)
    return dict(
        neutral=clip["neutral"],
        guides={method: result["guides"], **result.get("controls", {})},
        bridged=result["bridged"],
        information=result["wrist_information"],
    )


def stamp(clips):
    return sha256(json.dumps(clips, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sources():
    files = (
        "joint_refit",
        "skeleton_fit",
        "elbow_fit",
        "probe_wrist",
        "score_wrist",
        "score_joint_refit",
        "probe_joint_refit",
    )
    paths = [Path(f"scripts/{f}.py") for f in files]
    return {str(p): digest(p) for p in paths}


def replay():
    frozen = {}
    hashes = sources()
    with ProcessPoolExecutor(max_workers=9, mp_context=get_context("spawn")) as pool:
        for study in ("gripgate", "reserved", "shoulder", "radial"):
            clips, folder, paths = tracks(study)
            hashes.update({str(p): digest(p) for p in paths})
            jobs = {k: pool.submit(solve, k, c, folder) for k, c in clips.items()}
            frozen[study] = {k: j.result() for k, j in jobs.items()}
            print(study, len(jobs), stamp(frozen[study]), flush=True)
    if set(frozen) != set(STUDIES):
        raise ValueError("Incomplete replay")
    return frozen, hashes


if __name__ == "__main__":
    frozen, hashes = replay()
    from score_wrist import evaluate

    evaluate(frozen, hashes)
