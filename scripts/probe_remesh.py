"""Rebuilt surfaces, previously estimated palm motion and unseen perturbations."""

import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from fit_proportions import correct
from mesh_registration import variants
from probe_proportions import summary
from probe_registration import record
import triposr_pilot as pilot
import weapon_depth as depth

RESOLUTION = 112


def rebuild():
    out = subprocess.check_output(
        [
            "blender",
            "-b",
            "--factory-startup",
            "-t",
            "2",
            "-noaudio",
            "--python-exit-code",
            "1",
            "--python",
            "scripts/remesh_registration.py",
            "--",
            str(RESOLUTION),
        ],
        env=dict(os.environ, ALSOFT_DRIVERS="null"),
        text=True,
    )
    return dict(json.loads(line[8:]) for line in out.splitlines() if line.startswith("REBUILT="))


def measure(root, refrow, scale, shape, saved, targets):
    neutral = saved["neutral"]
    ref = dict(axes=depth.basis(neutral), grip=saved["origin"])
    with Image.open(root / refrow["folder"] / "unoccluded.png") as art:
        channel = art.getchannel("A")
        box = channel.point(lambda x: 255 if x >= 128 else 0).getbbox()
        alpha = np.array(channel)
    faces = np.array(shape["faces"], np.int32)
    raw = np.array(shape["vertices"])
    # The simulator uses Blender's neutral camera. Only the estimated axes go to the fitter.
    axes = record(refrow, scale)["axes"]
    cam = raw @ axes
    mixed = Rotation.from_euler("xyz", [-7, 4, 8], degrees=True).apply((raw * [1, 1.2, 0.65]) @ axes)
    conditions = dict(rebuilt=cam, mixed=mixed, expanded=cam * [1, 1, 1.5])
    candidates = {}
    for name, xyz in conditions.items():
        surface = xyz[:, [2, 0, 1]] * [-1, 1, -1]
        normalized = (surface - surface.mean(0)) / np.ptp(surface, axis=0).max()
        old = pilot.register(normalized, ref, box)
        aligned = variants(old, faces, ref, alpha)["aligned"]
        methods = dict(aligned=aligned)
        methods.update(correct(old, aligned, faces, ref, alpha))
        candidates[name] = methods

    rgb = np.zeros((*alpha.shape, 3), np.uint8)

    def score(grip, guide, mask):
        def iou(mesh):
            return pilot.iou(depth.render(mesh, rgb, ref["grip"], neutral, grip, guide), mask)

        baseline = iou(saved["solid"])
        return {
            k: [iou(dict(vertices=v, faces=faces)) for v in methods.values()] + [baseline]
            for k, methods in candidates.items()
        }

    result = [score(ref["grip"], neutral, alpha >= 128)]
    for key, item, expected in targets:
        with Image.open(root / key / "unoccluded.png") as im:
            row = score(item["pose"][:2], item["guide"], np.asarray(im.getchannel("A")) >= 128)
        if row["rebuilt"][-1] != expected:
            raise ValueError(f"Original geometry control changed for {key}")
        result.append(row)
    # Keep the new method last for the paired comparison.
    names = ["aligned", "free", "plane", "parametric", "metric"]
    for row in result:
        for values in row.values():
            values[-2:] = values[-2:][::-1]
    return refrow["name"], names, result


def run():
    shapes = rebuild()
    tasks = []
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        for study, source in [("designs", "depth"), ("shoulder", "shoulder")]:
            root = Path(f"runs/blender-{source}/fresh")
            dest = Path("runs/blender-depth") / study
            bench = json.loads(Path(f"docs/benchmarks/blender-depth-{study}.json").read_text())
            for key in ["predictions", "frames"]:
                if sha256((dest / f"{key}.json").read_bytes()).hexdigest() != bench[key]:
                    raise ValueError("Frozen experiment changed")
            frozen = json.loads((dest / "predictions.json").read_text())
            previous = {
                r["folder"]: r["solid"]["amodal"] for r in json.loads((dest / "frames.json").read_text())
            }
            data = json.loads((root / "frames.json").read_text())
            scale = data["size"] / data["ortho_scale"]
            for row in data["frames"]:
                if row["body"] != "fresh-3" or not row["reference"]:
                    continue
                key = row["folder"]
                targets = [(k, v, previous[k]) for k, v in frozen["records"].items() if v["ref"] == key]
                if len(targets) != 30:
                    raise ValueError(key)
                tasks.append(
                    pool.submit(measure, root, row, scale, shapes[row["name"]], frozen["refs"][key], targets)
                )
        cases = [j.result() for j in tasks]
    if len(cases) != 16:
        raise ValueError("Missing designs or views")
    print(cases[0][1])
    report = summary(cases)
    report["resolution"] = RESOLUTION
    report["triangles"] = {k: len(v["faces"]) for k, v in shapes.items()}
    report["hashes"] = {
        f: sha256(Path("scripts", f).read_bytes()).hexdigest()
        for f in [
            "fit_proportions.py",
            "probe_proportions.py",
            "probe_remesh.py",
            "remesh_registration.py",
            "mesh_registration.py",
            "triposr_pilot.py",
            "weapon_depth.py",
        ]
    }
    Path("docs/benchmarks/blender-remesh.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
