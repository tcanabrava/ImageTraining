"""Diagnose zero-overlap layers with synthetic labels, after the radial comparison."""

from pathlib import Path
import torch

from equipment_fitter.data import save_json
from measure_consensus import score
from measure_palm_anatomy import digest, fresh
import palm_radial as radial
from report_gripgate import rig_pose, substitute
from report_pause import load
from train_joint_grip import read


def run():
    report, frozen, rows = load(radial.OUTPUT)
    data = fresh(read(radial.CONFIG), radial.OUTPUT)
    keys = {r["folder"] for r in rows if r["geometry"]["visible"] == 0}
    if not keys or len(keys) != report["scores"]["geometry"]["zero"]:
        raise ValueError("Expected complete misses on the new paths")
    selected = [(r, ref) for r, ref in data[-1] if r["folder"] in keys]
    records = {}
    for row, ref in selected:
        key = row["folder"]
        target = row["parts"][0]
        p = frozen["records"][key]["poses"]["geometry"]
        records[key] = dict(
            poses=dict(geometry=p, **substitute(p, target), rig_basis=rig_pose(ref["parts"][0], target))
        )
    methods = tuple(next(iter(records.values()))["poses"])
    dest = radial.OUTPUT / "misses"
    dest.mkdir(exist_ok=True)
    policy = dict(source=report["prediction_sha256"], script=digest(Path(__file__)), diagnostic=True)
    controls = score(
        (*data[:-1], selected), radial.OUTPUT / "fresh-test", dest, records, policy, methods=methods
    )
    if any(row["geometry"]["visible"] != 0 for row in controls):
        raise ValueError("Changed original miss")
    cases = {r["folder"]: {m: r[m]["visible"] for m in methods} for r in controls}
    save_json(
        Path("docs/benchmarks/blender-palm-radial-misses.json"),
        dict(policy=policy, test=read(dest / "comparison.json"), visible=cases),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
