"""Branch from frozen skeleton tracks, using only each clip's original body alpha."""

import argparse
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import elbow_fit
from skeleton_fit import Surface
import solve_skeleton as skeleton

ROOT = Path("runs/blender-elbow")
CONFIG = Path("configs/blender-elbow.json")
STUDIES = ("radial", "gripgate", "reserved")


def inputs(study):
    if study == "reserved":
        return ROOT / "base.json", ROOT / "fresh-test/flat"
    replay = study == "gripgate"
    return skeleton.ROOT / ("replay-tracks.json" if replay else "tracks.json"), skeleton.source(replay)


def protocol(study):
    return dict(
        base=skeleton.digest(inputs(study)[0]),
        solver=skeleton.digest(Path(elbow_fit.__file__)),
        runner=skeleton.digest(Path(__file__)),
        protocol=skeleton.protocol(),
    )


def solve(task):
    clip, paths = task
    frames = [skeleton.alpha(p) for p in paths]
    if [sha256(a.tobytes()).hexdigest() for a in frames] != clip["input_hashes"]:
        raise ValueError("Body silhouettes changed")
    return elbow_fit.fit(Surface(), clip, frames[1:])


def run(study):
    path, folder = inputs(study)
    output = ROOT / f"{study}.json"
    if output.exists():
        raise FileExistsError(output)
    saved = json.loads(path.read_text())
    policy = protocol(study)
    if saved["protocol"] != policy["protocol"]:
        raise ValueError("Changed skeleton code or template data")
    tasks = {}
    for name, clip in saved["clips"].items():
        n = len(clip["input_hashes"]) - 1
        paths = [
            folder / Path(name).parent / "neutral/base.png",
            *[folder / f"{name}-{j}/base.png" for j in range(n)],
        ]
        tasks[name] = clip, paths
    results = {}
    with get_context("spawn").Pool(8) as pool:
        for name, result in zip(tasks, pool.imap(solve, tasks.values()), strict=True):
            results[name] = result
            print(name, flush=True)
    if policy != protocol(study):
        raise ValueError("Changed inputs during solve")
    with output.open("x") as out:
        json.dump(dict(policy=policy, clips=results), out)
    print("Frozen", output, skeleton.digest(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    run(parser.parse_args().study)
