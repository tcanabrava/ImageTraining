"""Measure how much of a known wrist rotation survives in the body alpha."""

from itertools import combinations
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from confirm_joint_refit import render
from probe_joint_refit import alpha, digest, read

CONFIG = Path("configs/blender-palm-gripgate.json")
ROLLS = [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4]


def original_clip(motion, indices):
    from probe_wrist import solve, tracks, CONTROLS, sources

    name = f"fresh-0/front/{motion}"
    base, folder, paths = tracks("gripgate")
    clip = solve(name, base[name], folder, CONTROLS + ("joint", "steady"))
    from score_joint_refit import study_data, score, banks, stats

    banks.initialize()
    hashes = sources() | {str(p): digest(p) for p in [*paths, banks.BASELINE]}
    tasks, _ = study_data("gripgate", base | {name: clip}, hashes)
    rows = [row for task in tasks if task[4] is clip for row in score(task)]
    by_frame = {}
    for i in indices:
        pair = [r for r in rows if f"{motion}-{i}/" in r["folder"]]
        if len(pair) != 2:
            raise ValueError("Expected sword and axe for each pose")
        by_frame[i] = stats(pair, list(clip["guides"]))
        by_frame[i]["information"] = clip["information"][i]
    return by_frame, hashes, alpha(folder / f"{name}-7/base.png")


def experiment(temp):
    src = read(CONFIG)
    motion = "risecontinue"
    poses = {f"frame{i}": i for i in (5, 6, 7, 8, 9, 10)}
    original, hashes, center = original_clip(motion, poses.values())
    config = dict(
        profiles=src["profiles"][:1],
        views={"front": src["views"]["front"]},
        designs=["tapered-longsword"],
        phases=len(ROLLS),
        motions={k: src["motions"][motion] for k in poses},
        controls={k: src["controls"][motion] for k in poses},
        timing={k: [src["timing"][motion][i]] * len(ROLLS) for k, i in poses.items()},
        wrist={k: ROLLS for k in poses},
    )
    path = temp / "config.json"
    path.write_text(json.dumps(config))
    render(temp, path)
    root = temp / "fresh"
    manifest = read(root / "frames.json")
    report = dict(
        roll_radians=ROLLS,
        source=digest(CONFIG),
        script=digest(Path(__file__)),
        manifest=digest(root / "frames.json"),
        hashes=hashes,
        poses={},
    )
    for key in poses:
        data = {int(r["pose"].rsplit("-", 1)[1]): r for r in manifest["frames"] if r["clip"] == key}
        frames = []
        for i in range(len(ROLLS)):
            row = data[i]
            p = root / row["folder"]
            axis = np.array(row["parts"][0]["axes"][0][:2])
            frames.append(
                (
                    alpha(p.parent / "base.png"),
                    axis / np.linalg.norm(axis),
                    alpha(p / "unoccluded.png") >= 128,
                )
            )
        if poses[key] == 7 and not np.array_equal(center, frames[ROLLS.index(0)][0]):
            raise ValueError("Neutral twist does not reproduce original mask")
        pairs = []
        for i, j in combinations(range(len(ROLLS)), 2):
            a, x, u = frames[i]
            b, y, v = frames[j]
            pairs.append(
                dict(
                    rolls=[ROLLS[i], ROLLS[j]],
                    changed=int((a != b).sum()),
                    direction=float(np.degrees(np.arccos(np.clip(x @ y, -1, 1)))),
                    full_iou=float((u & v).sum() / (u | v).sum()),
                )
            )
        same = [p for p in pairs if p["changed"] == 0]
        report["poses"][key] = dict(
            equal_pairs=len(same),
            widest_equal=max(same, key=lambda p: p["direction"], default=None),
            extremes=next(p for p in pairs if p["rolls"] == [ROLLS[0], ROLLS[-1]]),
        )
        print(key, report["poses"][key], flush=True)
        report["poses"][key]["original"] = original[poses[key]]
    Path("docs/benchmarks/blender-wrist-twist.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("The in-memory render requires a tmpfs temporary directory")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        experiment(Path(work))
