"""Simulate shape errors in memory. All targets are held back until after registration."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from probe_registration import meshes, record
from fit_proportions import correct
from mesh_registration import variants
import triposr_pilot as pilot
import weapon_depth as depth


def corrupt(vertices, axes):
    cam = vertices @ axes
    yield "clean", cam
    yield "tilted", Rotation.from_euler("xyz", [4, -6, 5], degrees=True).apply(cam)
    yield "thick", (vertices * [1, 1, 2]) @ axes
    yield "wide", (vertices * [1, 1.35, 1]) @ axes
    yield "mixed", Rotation.from_euler("xyz", [-5, 7, -4], degrees=True).apply(
        (vertices * [1, 0.8, 1.6]) @ axes
    )
    yield "compressed", cam * [1, 1, 0.6]
    bent = vertices.copy()
    bent[:, 1] += (
        0.08 * np.ptp(vertices[:, 0]) * np.square(np.maximum(vertices[:, 0], 0) / vertices[:, 0].max())
    )
    yield "bent", bent @ axes


def measure(root, refrow, targets, scale, shape):
    ref = record(refrow, scale)
    vertices = np.array(shape["vertices"]) * scale
    faces = np.array(shape["faces"], np.int32)
    with Image.open(root / refrow["folder"] / "unoccluded.png") as art:
        channel = art.getchannel("A")
        box = channel.point(lambda x: 255 if x >= 128 else 0).getbbox()
        alpha = np.array(channel)
    candidates = {}
    for name, xyz in corrupt(vertices, ref["axes"]):
        raw = xyz[:, [2, 0, 1]] * [-1, 1, -1]
        normalized = (raw - raw.mean(0)) / np.ptp(raw, axis=0).max()
        old = pilot.register(normalized, ref, box)
        aligned = variants(old, faces, ref, alpha)["aligned"]
        methods = dict(aligned=aligned)
        methods.update(correct(old, aligned, faces, ref, alpha))
        candidates[name] = methods

    def scores(pose, mask):
        # A common pixel-aligned subcanvas covers every projection and target pixel.
        cloud = np.vstack([v for methods in candidates.values() for v in methods.values()])
        xy = cloud @ np.array(pose["axes"])[:, :2] + pose["grip"]
        y, x = np.nonzero(mask)
        lo = np.maximum(0, np.minimum([x.min(), y.min()], np.floor(xy.min(0)) - 1)).astype(int)
        hi = np.minimum(
            mask.shape[::-1], np.maximum([x.max() + 1, y.max() + 1], np.ceil(xy.max(0)) + 1)
        ).astype(int)
        mask = mask[lo[1] : hi[1], lo[0] : hi[0]]
        rgb = np.zeros((*mask.shape, 3), np.uint8)
        return {
            k: [
                pilot.iou(
                    depth.render(
                        dict(vertices=v, faces=faces),
                        rgb,
                        ref["grip"],
                        pilot.guide(ref),
                        np.array(pose["grip"]) - lo,
                        pilot.guide(pose),
                    ),
                    mask,
                )
                for v in methods.values()
            ]
            for k, methods in candidates.items()
        }

    result = [scores(ref, alpha >= 128)]
    for target in targets:
        with Image.open(root / target["folder"] / "unoccluded.png") as im:
            result.append(scores(record(target, scale), np.asarray(im.getchannel("A")) >= 128))
    return refrow["name"], list(methods), result


def summary(cases):
    methods = cases[0][1]
    stats = dict(layers=sum(len(rows) - 1 for _, _, rows in cases), references=len(cases), conditions={})
    for name in cases[0][2][0]:
        neutral = np.array([rows[0][name] for _, _, rows in cases])
        poses = np.array([r[name] for _, _, rows in cases for r in rows[1:]])
        print(
            name,
            "reference",
            np.round(neutral.mean(0) * 100, 2),
            "motion",
            np.round(poses.mean(0) * 100, 2),
            flush=True,
        )
        delta = poses[:, -1] - poses[:, 0]
        per_design = {}
        for design in sorted({c[0] for c in cases}):
            values = np.array([r[name] for k, _, rows in cases if k == design for r in rows[1:]])
            per_design[design] = dict(aligned=float(values[:, 0].mean()), metric=float(values[:, -1].mean()))
        stats["conditions"][name] = dict(
            neutral=dict(zip(methods, neutral.mean(0).tolist())),
            poses=dict(zip(methods, poses.mean(0).tolist())),
            misses=dict(zip(methods, (poses == 0).sum(0).tolist())),
            paired=dict(
                better=int((delta > 0).sum()), worse=int((delta < 0).sum()), worst=float(delta.min())
            ),
            designs=per_design,
        )
    return stats


def run(quick):
    shape = meshes()
    tasks = {}
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        for name in (["depth"] if quick else ["depth", "shoulder", "elbow"]):
            root = Path("runs/blender-" + name + "/fresh")
            data = json.loads((root / "frames.json").read_text())
            scale = data["size"] / data["ortho_scale"]
            groups = {}
            for r in data["frames"]:
                groups.setdefault((r["body"], r["view"], r["name"]), []).append(r)
            for (body, view, key), rows in groups.items():
                sample = name == "depth" and body == "fresh-0" and view == "left"
                if quick and not sample:
                    continue
                label = "pilot" if sample else ("elbow" if name == "elbow" else "remaining")
                (ref,) = [r for r in rows if r["reference"]]
                targets = [r for r in rows if not r["reference"]]
                job = pool.submit(measure, root, ref, targets, scale, shape[key])
                tasks.setdefault(label, []).append(job)
        report = {}
        for label, jobs in tasks.items():
            cases = [job.result() for job in jobs]
            print(label, cases[0][1], flush=True)
            report[label] = summary(cases)
    if not quick:
        expected = {"pilot": 180, "remaining": 1740, "elbow": 960}
        previous = json.loads(Path("docs/benchmarks/blender-registration.json").read_text())
        for label, n in expected.items():
            if report[label]["layers"] != n:
                raise ValueError("Missing frames")
            for condition, old in [("clean", "aligned"), ("tilted", "tilt_aligned")]:
                score = report[label]["conditions"][condition]["poses"]["aligned"]
                if abs(previous[label]["poses"][old] - score) > 1e-10:
                    raise ValueError(f"Original control changed: {label} {condition} {score}")
        report["hashes"] = {
            f: sha256(Path("scripts", f).read_bytes()).hexdigest()
            for f in [
                "fit_proportions.py",
                "probe_proportions.py",
                "probe_registration.py",
                "mesh_registration.py",
                "triposr_pilot.py",
                "weapon_depth.py",
                "weapon_raster.cpp",
                "skeleton_edges.cpp",
            ]
        }
        Path("docs/benchmarks/blender-proportions.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args().pilot)
