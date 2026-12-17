"""New motions for a fixed test of the shoulder retry against local elbow search."""

from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import fit_elbow
from solve_skeleton import batch, protocol, alpha, digest

ROOT = Path("runs/blender-shoulder")
CONFIG = Path("configs/blender-shoulder.json")
METHODS = ("regularized", "local", "shoulder")


def solve(task):
    clip, paths = task
    images = [alpha(p) for p in paths]
    if [sha256(a.tobytes()).hexdigest() for a in images] != clip["input_hashes"][1:]:
        raise ValueError("Body silhouettes changed")
    return fit_elbow.extend(clip, images)


def policy():
    return dict(
        skeleton=protocol(),
        config=digest(CONFIG),
        trial=digest(Path(__file__)),
        runner=digest(Path(fit_elbow.__file__)),
        elbow=digest(Path(fit_elbow.elbow_fit.__file__)),
        shoulder=digest(Path(fit_elbow.shoulder_fit.__file__)),
    )


def freeze():
    path = ROOT / "tracks.json"
    if path.exists():
        raise FileExistsError(path)
    stamp = policy()
    folder = ROOT / "fresh-test/flat"
    tracks = batch(folder)
    tasks = {
        k: (c, [folder / f"{k}-{i}/base.png" for i in range(len(c["input_hashes"]) - 1)])
        for k, c in tracks["clips"].items()
    }
    with get_context("spawn").Pool(8) as pool:
        results = dict(zip(tasks, pool.imap(solve, tasks.values()), strict=True))
    if policy() != stamp:
        raise ValueError("Solver changed during confirmation")
    with path.open("x") as out:
        json.dump(dict(policy=stamp, clips=results), out)
    print("Frozen", path, digest(path), flush=True)


def run():
    import torch
    from equipment_fitter.data import save_json
    from measure_consensus import assemble, metrics, score
    from measure_skeleton import pose
    from measure_temporal_palm import clip_inputs
    from report_lookahead import compare
    from train_joint_grip import read

    torch.set_num_threads(1)
    data = assemble(ROOT, CONFIG)
    dest = ROOT / "fresh-test"
    for _ in clip_inputs(data, dest, "flat"):
        pass
    if not (ROOT / "tracks.json").exists():
        freeze()
    saved = read(ROOT / "tracks.json")
    if saved["policy"] != policy():
        raise ValueError("Changed solver")
    clips = saved["clips"]
    records = {}
    for row, ref in data[-1]:
        k = row["folder"]
        name, t = k.rsplit("/", 1)[0].rsplit("-", 1)
        c = clips[name]
        p = ref["parts"][0]
        records[k] = dict(
            poses={
                m: pose(c["estimates"][m]["guides"][int(t)], c["neutral"], p["origin"][:2], p["axes"][0][:2])
                for m in METHODS
            }
        )
    stamp = dict(tracks=digest(ROOT / "tracks.json"), manifest=digest(data[0] / "frames.json"), **policy())
    rows = score(data, dest, dest, records, stamp, methods=METHODS)
    result = dict(
        policy=stamp,
        test=read(dest / "comparison.json"),
        paired=compare(rows, "local", "shoulder"),
        flagged=sum(len(c["flagged"]) for c in clips.values()),
        restarted=sum(len(c["estimates"]["shoulder"]["changed"]) for c in clips.values()),
        groups={
            key: metrics([r for r in rows if key in (r["motion"], r["view"], r["body"])], METHODS)
            for key in sorted({k for r in rows for k in (r["motion"], r["view"], r["body"])})
        },
    )
    save_json(Path("docs/benchmarks/blender-shoulder.json"), result)


if __name__ == "__main__":
    run()
