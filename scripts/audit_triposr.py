"""Audit axis conventions and depth on saved neural meshes using only the neutral cutout to select axes."""

from itertools import permutations, product
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

import weapon_depth as depth
from mesh_registration import grip_depths
from triposr_pilot import guide, iou


def orientations():
    for order in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            matrix = np.eye(3)[:, order] * signs
            if np.linalg.det(matrix) > 0:
                yield matrix


def attach(xyz, faces, ref, box):
    lo, hi = xyz.min(0), xyz.max(0)
    a, b = np.array(box).reshape(2, 2)
    extent = max((hi - lo)[:2])
    if extent <= 0:
        raise ValueError("Degenerate projection")
    xyz = (xyz - (lo + hi) / 2) * (b - a).max() / extent
    xyz[:, :2] += (a + b) / 2 - ref["grip"]
    z = grip_depths(xyz, faces)
    if z is not None:
        xyz[:, 2] -= z[1]
    return xyz @ np.linalg.inv(ref["axes"])


def flatten(points, ref, scale):
    # Preserve the neutral projection and shrink depth normal to the palm plane.
    a = np.asarray(ref["axes"])
    out = points.copy()
    out[:, 2] *= scale
    out[:, :2] += np.outer(points[:, 2] - out[:, 2], a[2, :2]) @ np.linalg.inv(a[:2, :2])
    return out


def evaluate(key, group, folder):
    art = Image.open(f"inputs/{key}.png").convert("RGBA")
    rgb = depth.texture(art)
    alpha = art.getchannel("A").point(lambda x: 255 if x >= 128 else 0)
    box = alpha.getbbox()
    ref = group["neutral"]
    data = np.load(folder / (key + ".npz"))
    faces = data["faces"]

    def draw(vertices, target):
        return depth.render(
            dict(vertices=vertices, faces=faces), rgb, ref["grip"], guide(ref), target["grip"], guide(target)
        )

    def overlap(v):
        return iou(draw(v, ref), alpha)

    raw = data["vertices"]
    xyz = raw @ ref["axes"]
    candidates = [(overlap(raw), 0, raw)]
    for i, axis in enumerate(orientations(), 1):
        v = attach(xyz @ axis, faces, ref, box)
        candidates.append((overlap(v), i, v))
    _, axis, best = max(candidates, key=lambda row: row[0])
    meshes = dict(
        raw=raw,
        aligned=data["aligned"],
        plane=data["plane"],
        axis=best,
        thin=flatten(best, ref, 0.1),
        flat=flatten(best, ref, 0),
    )
    neutral = {m: overlap(v) for m, v in meshes.items()}
    moving = {m: [] for m in meshes}
    for record in group["targets"]:
        with Image.open(record["file"]) as mask:
            for m, v in meshes.items():
                moving[m].append(iou(draw(v, record), mask))
    return dict(
        axis=axis,
        triangles=len(faces),
        neutral=neutral,
        extent_px=np.ptp(xyz, axis=0).tolist(),
        moving={m: mean(s) for m, s in moving.items()},
    )


if __name__ == "__main__":
    folder = Path("results-cpu")
    data = json.loads(Path("pilot.json").read_text())
    report = {k: evaluate(k, g, folder) for k, g in data["designs"].items()}
    old = json.loads((folder / "scores.json").read_text())
    for k, r in report.items():
        for m in ("raw", "aligned", "plane"):
            expected = mean(row["triposr" if m == "raw" else m] for row in old["rows"] if row["design"] == k)
            if abs(r["moving"][m] - expected) > 1e-10:
                raise ValueError((k, m))
    (folder / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
