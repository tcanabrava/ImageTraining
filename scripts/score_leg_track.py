"""Measure foot identity, motion and visible boot fit on full ordered clips."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from boot_overlap import near_profile, reference_parts, transfer
from boot_crossing import ambiguous
from boot_fit import ROOT, split_warp
from confirm_boot_fit import render
from equipment_fitter.data import rgba
from garment_skeleton import rig, warp
from leg_track import rasterizer, track
from project_garment import premult, straight
from score_boot_fit import CHECKPOINT, frozen_frames, learned_model, predict
from score_garment_skeleton import appearance, metrics, read, scores
from project_boot_clip import build


def summary(rows):
    report = scores(rows)
    comparisons = dict(
        single=("ordered", "corrected", "mixed", "route"),
        tracked=("single", "mixed"),
        overlap=("tracked", "shared", "independent_overlap", "mixed"),
        independent_overlap=("single",),
    )
    for name, controls in comparisons.items():
        for control in controls:
            d = np.array([r["iou"][name] - r["iou"][control] for r in rows])
            report[name + "_vs_" + control] = dict(
                better=int((d > 0).sum()),
                worse=int((d < 0).sum()),
                worst=float(d.min()),
                case=rows[d.argmin()]["case"],
            )
    report["appearance"] = {
        k: {m: float(np.mean([r["appearance"][k][m] for r in rows])) for m in ("boundary_f1", "premult_mae")}
        for k in ("mixed", "single", "tracked", "overlap")
    }
    return report


def joint_errors(joints, truth, reference):
    result = {}

    # Difference the residual within clips only. L/R labels are never rematched.
    def crossed(p):
        return (p[..., 12, 0] - p[..., 13, 0]) * (reference[:, None, 12, 0] - reference[:, None, 13, 0]) < 0

    real = crossed(truth)
    for name, p in joints.items():
        pred = crossed(p)
        report = dict(
            true_crossed=int(real.sum()),
            missed=int((real & ~pred).sum()),
            false_alarm=int((~real & pred).sum()),
        )
        for i, k in enumerate(("position", "velocity", "acceleration")):
            diff = np.diff(p - truth, n=i, axis=1)
            report[k] = {
                label: float(np.linalg.norm(diff[:, :, j : j + 2], axis=-1).mean())
                for j, label in [(10, "knee"), (12, "ankle"), (14, "toe")]
            }
        result[name] = report
    return result


@torch.inference_mode()
def run(root, config, model_dir):
    torch.set_num_threads(1)
    meta = read(root / "poses.json")
    frames = list(frozen_frames(root, meta, True))
    count = len(meta["poses"]["holdout"])
    net = learned_model()
    draw = rasterizer(model_dir / "leg.so")
    template = dict(np.load(model_dir / "template.npz"))
    clips = []
    layers = []
    stamp = sha256()
    for start in range(0, len(frames), count):
        clip = frames[start : start + count]
        q = clip[0][8]
        y = np.stack([premult(v[7])[..., 3] for v in clip])
        paths = track(template, draw, q, y)
        paths["corrected"] = np.stack([v[10] for v in clip])
        paths["original"] = np.stack([v[9] for v in clip])
        for p in paths.values():
            stamp.update(p.tobytes())
        clips.append((clip[0][0], clip[0][1], q, paths, [v[5] for v in clip]))
        for body, view, pose, j, ref, dest, source, target, neutral, p, c, canonical in clip:
            assert np.array_equal(neutral, q) and (body, view) == clip[0][:2]
            for style in meta["styles"]:
                art = rgba(ref / (style + ".png"))
                a = premult(art)
                original = premult(predict(net, source, target, art))
                projections = {
                    k: split_warp(a, q, paths[k][j]) for k in ("ordered", "single", "tracked", "corrected")
                }
                parts = reference_parts(a, q)
                shared = transfer(parts, q, paths["tracked"][j], False)
                models = dict(
                    shared=shared,
                    overlap=transfer(parts, q, paths["tracked"][j], True) if near_profile(q) else shared,
                    independent_overlap=transfer(parts, q, paths["single"][j], near_profile(q)),
                    unet=original,
                    mixed=(warp(a, q, p, "boots") + original) / 2,
                    route=original if ambiguous(q, c, canonical) else projections["corrected"],
                    **projections,
                )
                pixels = {k: np.asarray(straight(m)) for k, m in models.items()}
                for image in pixels.values():
                    stamp.update(image.tobytes())
                layers.append((body, view, pose, style, dest, pixels))
    print("Frozen joints and RGBA", stamp.hexdigest(), flush=True)
    truth = np.stack([[rig(read(path / "joints.json"), 96) for path in dest] for *_, dest in clips])
    refs = np.stack([clip[2] for clip in clips])
    joints = {name: np.stack([clip[3][name] for clip in clips]) for name in clips[0][3]}
    rows = []
    for body, view, pose, style, dest, pixels in layers:
        target = rgba(dest / (style + ".png"))
        y = premult(target)[..., 3]
        rows.append(
            dict(
                case=f"{body}/{view}/{pose}/{style}",
                body=body,
                view=view,
                style=style,
                clip=f"{body}/{view}",
                iou={k: metrics(v[..., 3] / 255, y) for k, v in pixels.items()},
                appearance={
                    k: appearance(pixels[k], target) for k in ("mixed", "single", "tracked", "overlap")
                },
            )
        )
    result = summary(rows)
    result.update(frames=len(frames), predictions=stamp.hexdigest(), joints=joint_errors(joints, truth, refs))
    for key in ("style", "view", "body", "clip"):
        result[key] = {v: summary([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    if config.stem == "blender-boot-views":
        old = read(Path("docs/benchmarks/boot-views.json"))
        for k in ("unet", "mixed", "corrected", "route"):
            if result["scores"][k] != old["scores"][k]:
                raise ValueError(f"{k} changed on replay")
    sources = [
        "leg_track.py",
        "boot_overlap.py",
        "export_leg_template.py",
        "project_boot_clip.py",
        "score_leg_track.py",
        "leg_raster.cpp",
        "boot_fit.py",
        "boot_crossing.py",
        "garment_skeleton.py",
        "project_garment.py",
        "score_garment_skeleton.py",
        "score_boot_fit.py",
        "confirm_boot_fit.py",
        "render_mpfb_clothes_expanded.py",
        "render_mpfb_clothes.py",
    ]
    files = [config, CHECKPOINT, ROOT / "poses.json", *(Path("scripts") / s for s in sources)]
    result["hashes"] = {str(p): sha256(p.read_bytes()).hexdigest() for p in files}
    out = "leg-track-replay" if config.stem == "blender-boot-views" else config.stem.removeprefix("blender-")
    Path("docs/benchmarks/" + out + ".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["scores"], result["joints"]["tracked"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--replay", action="store_true")
    group.add_argument("--overlap", action="store_true")
    args = parser.parse_args()
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("Need RAM-backed /tmp")
    config = Path("configs/blender-boot-views.json" if args.replay else "configs/blender-leg-track.json")
    if args.overlap:
        config = Path("configs/blender-leg-overlap.json")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        root = Path(work)
        render(root, read(config))
        build(root)
        run(root, config, root)
