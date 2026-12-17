"""Reopen flagged shoulder fits using the frozen local tracks and body alpha alone."""

import json
from hashlib import sha256
from pathlib import Path
from multiprocessing import get_context
import shoulder_fit
from solve_elbow import ROOT, STUDIES, inputs, protocol, Surface
from solve_skeleton import digest, alpha


def solve(task):
    base, clip, paths = task
    frames = [alpha(p) for p in paths]
    if [sha256(a.tobytes()).hexdigest() for a in frames] != base["input_hashes"][1:]:
        raise ValueError("Body silhouettes changed")
    return shoulder_fit.fit(Surface(), base, frames, clip["estimates"]["local"], clip["costs"])


def policy(study):
    return dict(
        tracks=digest(ROOT / f"{study}.json"),
        implementation=digest(Path(shoulder_fit.__file__)),
        runner=digest(Path(__file__)),
        protocol=protocol(study),
    )


def run(study, pool):
    path, folder = inputs(study)
    base = json.loads(path.read_text())["clips"]
    saved = json.loads((ROOT / f"{study}.json").read_text())
    stamp = policy(study)
    if saved["policy"] != stamp["protocol"]:
        raise ValueError("Stale local fit")
    tasks = {}
    clips = {}
    for name, c in saved["clips"].items():
        if shoulder_fit.flagged(c["costs"]).size:
            tasks[name] = (base[name], c, [folder / f"{name}-{j}/base.png" for j in range(len(c["costs"]))])
        else:
            clips[name] = dict(c["estimates"]["local"], changed=[])
    for name, result in zip(tasks, pool.imap(solve, tasks.values()), strict=True):
        clips[name] = result
        print(study, name, result["changed"], flush=True)
    with (ROOT / f"{study}-shoulder.json").open("x") as out:
        json.dump(dict(policy=stamp, clips=clips), out, sort_keys=True)


if __name__ == "__main__":
    with get_context("spawn").Pool(8) as pool:
        for study in reversed(STUDIES):
            run(study, pool)
