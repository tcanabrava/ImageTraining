"""Check the reference-only rejection rule on known and reversed camera errors."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from fit_proportions import correct
from mesh_registration import variants
from probe_registration import record, meshes
import triposr_pilot as pilot
import weapon_depth as depth


def evaluate(root, rows, shape, scale):
    (refrow,) = [r for r in rows if r["reference"]]
    ref = record(refrow, scale)
    with Image.open(root / refrow["folder"] / "unoccluded.png") as art:
        channel = art.getchannel("A")
        box = channel.point(lambda x: 255 if x >= 128 else 0).getbbox()
        alpha = np.array(channel)
    faces = np.array(shape["faces"], np.int32)
    cam = np.array(shape["vertices"]) * scale @ ref["axes"]
    candidates = {}
    for direction, angles in [("tilted", [4, -6, 5]), ("other", [-6, 5, -4])]:
        xyz = Rotation.from_euler("xyz", angles, degrees=True).apply(cam)
        raw = xyz[:, [2, 0, 1]] * [-1, 1, -1]
        first = pilot.register((raw - raw.mean(0)) / np.ptp(raw, axis=0).max(), ref, box)
        aligned = variants(first, faces, ref, alpha)["aligned"]
        metric = correct(first, aligned, faces, ref, alpha)["metric"]
        rejected = pilot.guard(aligned, metric, faces, ref, alpha) is aligned
        candidates[direction] = (metric, aligned if rejected else None)
    rgb = np.zeros((*alpha.shape, 3), np.uint8)
    scores = {name: [] for name in candidates}
    for r in rows:
        if r["reference"]:
            continue
        pose = record(r, scale)
        with Image.open(root / r["folder"] / "unoccluded.png") as im:
            target = np.asarray(im.getchannel("A")) >= 128

        def iou(v):
            pred = depth.render(
                dict(vertices=v, faces=faces),
                rgb,
                ref["grip"],
                pilot.guide(ref),
                pose["grip"],
                pilot.guide(pose),
            )
            return pilot.iou(pred, target)

        for name, (metric, replacement) in candidates.items():
            previous = iou(metric)
            scores[name].append((previous, iou(replacement) if replacement is not None else previous))
    return {k: (refrow["folder"], v, candidates[k][1] is not None) for k, v in scores.items()}


def run():
    shapes = meshes()
    tasks = []
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        for name in ["depth", "shoulder", "elbow"]:
            root = Path("runs/blender-" + name + "/fresh")
            data = json.loads((root / "frames.json").read_text())
            groups = {}
            for r in data["frames"]:
                groups.setdefault((r["body"], r["view"], r["name"]), []).append(r)
            for (_, _, key), rows in groups.items():
                tasks.append(
                    pool.submit(evaluate, root, rows, shapes[key], data["size"] / data["ortho_scale"])
                )
        results = [j.result() for j in tasks]
    output = {}
    for k in ("tilted", "other"):
        pairs = np.array([p for r in results for p in r[k][1]])
        delta = pairs[:, 1] - pairs[:, 0]
        if len(pairs) != 2880:
            raise ValueError("Incomplete pose set")
        output[k] = dict(
            layers=len(pairs),
            references=len(results),
            rejected=[r[k][0] for r in results if r[k][2]],
            metric=float(pairs[:, 0].mean()),
            guarded=float(pairs[:, 1].mean()),
            better=int((delta > 0).sum()),
            worse=int((delta < 0).sum()),
            worst=float(delta.min()),
        )
        print(k, output[k], flush=True)
    output["hashes"] = {
        f: sha256(Path("scripts", f).read_bytes()).hexdigest()
        for f in ["probe_guard.py", "fit_proportions.py", "triposr_pilot.py", "mesh_registration.py"]
    }
    Path("docs/benchmarks/blender-registration-guard.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
