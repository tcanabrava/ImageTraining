"""Fit skeleton tracks without loading target weapon layers."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

from joint_refit import fit
from probe_joint_refit import tracks, digest, alpha, surface


def estimate(clip, name, folder):
    hashes = clip["input_hashes"][1:]
    frames = [alpha(folder / f"{name}-{i}/base.png") for i in range(len(hashes))]
    if [sha256(a.tobytes()).hexdigest() for a in frames] != hashes:
        raise ValueError("Body masks changed")
    result = fit(surface(), clip, frames, method="jerk")
    return dict(
        jerk=result,
        neutral=clip["neutral"],
        shape=clip["shape"],
        camera=clip["camera"],
        hashes=hashes,
    )


def replay():
    frozen, hashes = {}, {}
    for script in ("joint_refit", "skeleton_fit", "probe_joint_refit", "probe_wrist_paths"):
        path = Path(f"scripts/{script}.py")
        hashes[str(path)] = digest(path)
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        for study in ("gripgate", "radial", "reserved", "shoulder"):
            clips, folder, paths = tracks(study)
            hashes.update({str(p): digest(p) for p in paths})
            jobs = {k: pool.submit(estimate, c, k, folder) for k, c in clips.items()}
            frozen[study] = {k: j.result() for k, j in jobs.items()}
            print(study, len(jobs), flush=True)
    return frozen, hashes


if __name__ == "__main__":
    frozen, hashes = replay()
    from score_wrist_paths import run

    run(frozen, hashes)
