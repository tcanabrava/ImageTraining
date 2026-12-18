"""Measure whether extra neutral views help during a turn."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from garment_skeleton import rig
from leg_track import rasterizer
from moving_legs import estimate
from project_boot_facings import choose
from project_boot_clip import tile
from project_garment import premult
from project_moving_boots import layers
from score_garment_skeleton import read, metrics, scores
from score_moving_legs import render


def summary(rows):
    report = scores(rows)
    diff = np.array([r["iou"]["selected"] - r["iou"]["initial"] for r in rows])
    report["vs_initial"] = dict(
        better=int((diff > 0).sum()),
        worse=int((diff < 0).sum()),
        worst=float(diff.min()),
        case=rows[diff.argmin()]["case"],
    )
    return report


def config(name):
    return Path(f"configs/blender-moving-{name}.json")


def run(root, extra, name):
    meta = read(root / "poses.json")
    aux = read(extra / "poses.json")
    (body,) = meta["bodies"]
    orient = ["minus15", "minus30"] if name == "pivot" else ["plus15", "plus30"]
    targets = [p for p in meta["poses"] if p not in orient]
    template = dict(np.load(root / "template.npz"))
    draw = rasterizer(root / "leg.so")
    stamp = sha256()
    frozen = []
    selected = {}
    for view in meta["views"]:
        base = root / "renders" / body
        refs = [base / "reference/neutral" / view] + [
            extra / "renders" / body / "holdout" / p / view for p in orient
        ]
        dest = [base / "holdout" / pose / view for pose in targets]
        sources = [(rig(read(d / "joints.json"), 96), tile(d / "base.png")[..., 3]) for d in refs]
        y = np.stack([tile(d / "base.png")[..., 3] for d in dest])
        indices = choose(sources, y)
        selected[view] = indices.tolist()
        stamp.update(indices.tobytes())
        paths = [estimate(template, draw, q, source, y)["refined"] for q, source in sources]
        for style in meta["styles"]:
            options = []
            for ref, (q, _), points in zip(refs, sources, paths):
                art = tile(ref / (style + ".png"))
                masks = np.array([premult(im)[..., 3] for im in layers(art, q, points)])
                stamp.update(masks.tobytes())
                options.append(masks)
            frozen.append((view, style, dest, indices, np.stack(options)))
        print(view, indices, flush=True)
    print("Frozen choices and options", stamp.hexdigest(), flush=True)
    # True yaw enters only this diagnostic comparison.
    yaw = np.array([0] + [aux["poses"][p][-1] for p in orient])
    nearest = np.abs(np.array([meta["poses"][p][-1] for p in targets])[:, None] - yaw).argmin(1)
    rows = []
    for view, style, dest, indices, masks in frozen:
        for i, d in enumerate(dest):
            y = tile(d / (style + ".png"))[..., 3]
            values = [metrics(m[i], y) for m in masks]
            rows.append(
                dict(
                    case=f"{view}/{targets[i]}/{style}",
                    view=view,
                    style=style,
                    iou=dict(
                        initial=values[0],
                        selected=values[indices[i]],
                        nearest_yaw=values[nearest[i]],
                        best_of_three=max(values),
                    ),
                )
            )
    result = summary(rows)
    for k in ("style", "view"):
        result[k] = {v: summary([r for r in rows if r[k] == v]) for v in sorted({r[k] for r in rows})}
    if name != "pivot":
        old = read(Path(f"docs/benchmarks/moving-{name}.json"))
        if result["scores"]["initial"] != old["scores"]["refined"]:
            raise ValueError("Single reference baseline changed")
    result.update(
        frames=len(targets) * len(selected),
        predictions=stamp.hexdigest(),
        selected=selected,
        nearest_yaw=nearest.tolist(),
    )
    files = [
        config(name),
        Path("scripts/score_boot_facings.py"),
        Path("scripts/project_boot_facings.py"),
        Path("scripts/moving_legs.py"),
        Path("scripts/project_moving_boots.py"),
        Path("scripts/score_moving_legs.py"),
        Path("scripts/render_moving_legs.py"),
    ]
    if name != "pivot":
        files.append(config("facing"))
    result["hashes"] = {str(f): sha256(f.read_bytes()).hexdigest() for f in files}
    Path(f"docs/benchmarks/facings-{name}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["scores"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("control", "turn", "pivot"))
    args = parser.parse_args()
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("Need RAM-backed /tmp")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        main = Path(work) / "clip"
        extra = Path(work) / "facing"
        render(main, config(args.study))
        if args.study == "pivot":
            extra = main
        else:
            render(extra, config("facing"))
        run(main, extra, args.study)
