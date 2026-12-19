"""Test walking, lateral stepping and turning on rendered fixed-camera clips."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import os
import subprocess
import shutil
import tempfile

import numpy as np
from PIL import Image

from garment_skeleton import rig
from leg_track import rasterizer, track
from moving_legs import estimate
from project_boot_clip import tile
from project_garment import premult
from project_moving_boots import layers
from score_garment_skeleton import appearance, metrics, read, scores
from boot_fit import ROOT
from project_boot_clip import build


def render(root, path, *, export_geometry=False, lofts=(), outward=0.0, bindings=None):
    build(root)
    assets = root / "makeclothes"
    assets.mkdir()
    for f in (ROOT / "makeclothes").glob("boots-*"):
        shutil.copyfile(f, assets / f.name)
    config = json.loads(path.read_text())
    if export_geometry:
        config["export_geometry"] = True
    training = json.loads((ROOT / "poses.json").read_text())
    config["styles"] = {k: v for k, v in training["styles"].items() if v["category"] == "boots"}
    if bindings is not None:
        config["styles"] = {}
    for design in lofts:
        for mode in bindings or ("rigid",):
            suffix = "" if mode == "rigid" else "-" + mode
            config["styles"]["boots-" + design + suffix] = dict(
                category="boots", split="holdout", loft=design, outward=outward, binding=mode
            )
    (root / "poses.json").write_text(json.dumps(config))
    proc = subprocess.run(
        [
            "blender",
            "-b",
            "--factory-startup",
            "-t",
            "6",
            "--python-exit-code",
            "1",
            "--python",
            "scripts/render_moving_legs.py",
            "--",
            root,
        ],
        env=dict(
            os.environ, BLENDER_USER_RESOURCES=str(root / "profile"), ALSOFT_DRIVERS="null", TMPDIR=str(root)
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode:
        raise RuntimeError(proc.stdout[-2000:])


def summarize(rows):
    report = scores(rows)
    for name in ("fixed", "translated", "rescore", "lateral", "lateral_single"):
        delta = np.array([r["iou"]["refined"] - r["iou"][name] for r in rows])
        report["vs_" + name] = dict(
            better=int((delta > 0).sum()),
            worse=int((delta < 0).sum()),
            worst=float(delta.min()),
            case=rows[delta.argmin()]["case"],
        )
    report["appearance"] = {
        k: {m: float(np.mean([r["appearance"][k][m] for r in rows])) for m in ("boundary_f1", "premult_mae")}
        for k in ("fixed", "refined")
    }
    return report


def errors(clips):
    truth = np.stack([c["truth"] for c in clips])
    result = {}
    for name in clips[0]["paths"]:
        points = np.stack([c["paths"][name] for c in clips])
        diff = points - truth
        initial = np.array([c["q"][12, 0] - c["q"][13, 0] for c in clips])

        def crossing(p):
            return (p[:, :, 12, 0] - p[:, :, 13, 0]) * initial[:, None] < 0

        result[name] = dict(
            true_crossings=int(crossing(truth).sum()),
            order_errors=int((crossing(truth) != crossing(points)).sum()),
        )
        for i, k in enumerate(("position", "velocity", "acceleration")):
            residual = np.diff(diff, n=i, axis=1)
            result[name][k] = {
                label: float(np.linalg.norm(residual[:, :, j : j + 2], axis=-1).mean())
                for j, label in [(8, "hip"), (10, "knee"), (12, "ankle"), (14, "toe")]
            }
    return result


def predict(root):
    meta = read(root / "poses.json")
    poses = list(meta["poses"].get("holdout", meta["poses"]))
    template = dict(np.load(root / "template.npz"))
    draw = rasterizer(root / "leg.so")
    clips = []
    stamp = sha256()
    for body in meta["bodies"]:
        base = root / "renders" / body
        for view in meta["views"]:
            ref = base / "reference/neutral" / view
            q = rig(read(ref / "joints.json"), 96)
            source = tile(ref / "base.png")[..., 3]
            dest = [base / "holdout" / pose / view for pose in poses]
            targets = np.stack([tile(d / "base.png")[..., 3] for d in dest])
            paths = estimate(template, draw, q, source, targets, controls=True)
            paths["fixed"] = track(template, draw, q, targets)["tracked"]
            for points in paths.values():
                stamp.update(points.tobytes())
            predictions = {}
            for style in meta["styles"]:
                art = tile(ref / (style + ".png"))
                predictions[style] = {k: list(layers(art, q, p)) for k, p in paths.items()}
                for images in predictions[style].values():
                    for image in images:
                        stamp.update(image.tobytes())
            clips.append(
                dict(body=body, view=view, ref=ref, dest=dest, q=q, paths=paths, predictions=predictions)
            )
            print("Fitted", body, view, flush=True)
    print("Frozen joints and RGBA", stamp.hexdigest(), flush=True)
    return clips, stamp.hexdigest()


def run(root, config):
    clips, stamp = predict(root)
    rows = []
    for clip in clips:
        body, view = clip["body"], clip["view"]
        truth = np.stack([rig(read(d / "joints.json"), 96) for d in clip["dest"]])
        clip["truth"] = truth
        for style, pred in clip["predictions"].items():
            art = tile(clip["ref"] / (style + ".png"))
            pred["true_joints"] = list(layers(art, clip["q"], truth))
            for i, dest in enumerate(clip["dest"]):
                with Image.open(dest / (style + ".png")) as im:
                    target = im.convert("RGBA")
                alpha = premult(target)[..., 3]
                rows.append(
                    dict(
                        case=f"{body}/{view}/{dest.parent.name}/{style}",
                        body=body,
                        view=view,
                        style=style,
                        clip=f"{body}/{view}",
                        iou={
                            name: metrics(premult(images[i])[..., 3], alpha) for name, images in pred.items()
                        },
                        appearance={name: appearance(pred[name][i], target) for name in ("fixed", "refined")},
                    )
                )
    result = summarize(rows)
    result.update(frames=sum(len(c["dest"]) for c in clips), predictions=stamp, joints=errors(clips))
    for k in ("view", "body", "style", "clip"):
        result[k] = {v: summarize([r for r in rows if r[k] == v]) for v in sorted({r[k] for r in rows})}
    for view, entry in result["view"].items():
        entry["joints"] = errors([c for c in clips if c["view"] == view])
    files = [config, ROOT / "poses.json", *sorted((ROOT / "makeclothes").glob("boots-*"))]
    files.extend(
        Path("scripts") / s
        for s in (
            "moving_legs.py",
            "project_moving_boots.py",
            "render_moving_legs.py",
            "score_moving_legs.py",
            "render_mpfb_clothes_expanded.py",
            "render_mpfb_clothes.py",
            "leg_track.py",
            "export_leg_template.py",
            "project_boot_clip.py",
            "leg_raster.cpp",
            "boot_overlap.py",
            "garment_skeleton.py",
            "project_garment.py",
            "score_garment_skeleton.py",
            "confirm_boot_fit.py",
        )
    )
    result["hashes"] = {str(p): sha256(p.read_bytes()).hexdigest() for p in files}
    out = config.stem.removeprefix("blender-")
    if out == "leg-track":
        old = read(Path("docs/benchmarks/leg-track.json"))
        if result["scores"]["fixed"] != old["scores"]["overlap"]:
            raise ValueError("Stationary replay changed")
        out = "moving-stationary"
    Path("docs/benchmarks/" + out + ".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["scores"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("legs", "confirm", "turn", "control", "stationary"))
    args = parser.parse_args()
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("Need RAM-backed /tmp")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        root = Path(work)
        if args.study == "stationary":
            from confirm_boot_fit import render as stationary

            config = Path("configs/blender-leg-track.json")
            stationary(root, read(config))
            build(root)
        else:
            config = Path(f"configs/blender-moving-{args.study}.json")
            render(root, config)
        run(root, config)
