"""Measure registration alone with known Blender meshes. No neural model is involved."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import os
from pathlib import Path
import subprocess
from hashlib import sha256
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

import mesh_registration
import triposr_pilot as pilot
import weapon_depth as depth


def meshes():
    result = subprocess.check_output(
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
            "scripts/registration_meshes.py",
        ],
        env=dict(os.environ, ALSOFT_DRIVERS="null"),
        text=True,
    )
    return json.loads(next(l[7:] for l in result.splitlines() if l.startswith("MESHES=")))


def record(row, scale):
    part = row["parts"][0]
    axes = np.array(part["axes"])
    axes[:, 2] *= scale
    return dict(axes=axes / np.linalg.norm(axes, axis=1, keepdims=True), grip=part["origin"][:2])


def dense_points(vertices, faces):
    # Barycentric subdivision samples for the original nearest-vertex estimator.
    # No need to re-triangulate, as subdivision leaves the rendered surface unchanged.
    triangles = vertices[faces]
    longest = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2).max(1)
    n = np.maximum(1, np.ceil(longest).astype(int))
    samples = [vertices]
    for k in np.unique(n[n > 1]):
        i, j = np.tril_indices(k + 1)
        weights = np.column_stack([k - i, i - j, j]) / k
        samples.append((weights @ triangles[n == k]).reshape(-1, 3))
    return np.vstack(samples)


def measure_reference(root, refrow, targets, scale, mesh):
    ref = record(refrow, scale)
    origin = ref["grip"]
    vertices = np.array(mesh["vertices"]) * scale
    faces = np.array(mesh["faces"], np.int32)
    art = Image.open(root / refrow["folder"] / "unoccluded.png").convert("RGBA")
    alpha = art.getchannel("A")
    box = alpha.point(lambda x: 255 if x >= 128 else 0).getbbox()
    rgb = np.zeros((art.height, art.width, 3), np.uint8)
    candidates = dict(known=vertices)
    cam = vertices @ ref["axes"]
    for prefix, rot in [("", [0, 0, 0]), ("tilt_", [4, -6, 5])]:
        xyz = Rotation.from_euler("xyz", rot, degrees=True).apply(cam)
        # Discard placement and size before exposing the single-view surface.
        raw = xyz[:, [2, 0, 1]] * [-1, 1, -1]
        normalized = (raw - raw.mean(0)) / np.ptp(raw, axis=0).max()
        old = pilot.register(normalized, ref, box)
        candidates[prefix + "vertex"] = old
        candidates.update(
            {prefix + k: v for k, v in mesh_registration.variants(old, faces, ref, np.asarray(alpha)).items()}
        )
        samples = dense_points(raw, faces)
        candidates[prefix + "dense"] = pilot.register(samples, ref, box)[: len(vertices)]

    def score(pose, mask):
        return {
            k: pilot.iou(
                depth.render(
                    dict(vertices=v, faces=faces),
                    rgb,
                    origin,
                    pilot.guide(ref),
                    pose["grip"],
                    pilot.guide(pose),
                ),
                mask,
            )
            for k, v in candidates.items()
        }

    neutral = score(ref, np.asarray(alpha) >= 128)
    rows = []
    for target in targets:
        with Image.open(root / target["folder"] / "unoccluded.png") as im:
            values = score(record(target, scale), np.asarray(im.getchannel("A")) >= 128)
        rows.append(values)
    return neutral, rows


def summary(groups):
    neutral = [a for a, _ in groups]
    rows = [r for _, scores in groups for r in scores]

    def means(items):
        return {k: float(np.mean([r[k] for r in items])) for k in items[0]}

    return dict(
        n=len(rows),
        neutral=means(neutral),
        poses=means(rows),
        misses={k: sum(r[k] == 0 for r in rows) for k in rows[0]},
        paired={
            prefix
            + "aligned_vs_dense": dict(
                better=sum(r[prefix + "aligned"] > r[prefix + "dense"] for r in rows),
                worse=sum(r[prefix + "aligned"] < r[prefix + "dense"] for r in rows),
                worst_change=min(r[prefix + "aligned"] - r[prefix + "dense"] for r in rows),
            )
            for prefix in ("", "tilt_")
        },
    )


def run():
    shapes = meshes()
    groups = {}
    jobs = []
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        for name in ["depth", "shoulder", "elbow"]:
            root = Path("runs/blender-" + name + "/fresh")
            data = json.loads((root / "frames.json").read_text())
            scale = data["size"] / data["ortho_scale"]
            cases = {}
            for row in data["frames"]:
                cases.setdefault((row["body"], row["view"], row["name"]), []).append(row)
            for (body, view, key), rows in cases.items():
                label = "elbow" if name == "elbow" else "remaining"
                if (name, body, view) == ("depth", "fresh-0", "left"):
                    label = "pilot"
                (ref,) = [r for r in rows if r["reference"]]
                targets = [r for r in rows if not r["reference"]]
                if len(targets) != (60 if name == "elbow" else 30):
                    raise ValueError("Incomplete clip")
                job = pool.submit(measure_reference, root, ref, targets, scale, shapes[key])
                jobs.append((label, key, job))
        for label, key, job in jobs:
            groups.setdefault(label, []).append((key, job.result()))
            if label == "pilot" and len(groups[label]) == 6:
                print(label, summary([c for _, c in groups[label]])["poses"], flush=True)
    report = {}
    for k, g in groups.items():
        report[k] = summary([c for _, c in g])
        report[k]["designs"] = {
            name: summary([c for key, c in g if key == name])["poses"]
            for name in sorted(set(key for key, _ in g))
        }
        print(k, report[k]["poses"], flush=True)
    report["hashes"] = {
        f: sha256(Path("scripts", f).read_bytes()).hexdigest()
        for f in [
            "registration_meshes.py",
            "probe_registration.py",
            "mesh_registration.py",
            "triposr_pilot.py",
            "weapon_depth.py",
            "weapon_raster.cpp",
            "skeleton_fit.py",
            "skeleton_edges.cpp",
            "mpfb_equipment_designs.py",
            "render_mpfb_props.py",
        ]
    }
    Path("docs/benchmarks/blender-registration.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
