"""Measure one-view boot reconstruction against one and three supplied references."""

import argparse
from hashlib import sha256
import json
import subprocess
import tempfile
from PIL import Image
from score_moving_legs import render
from pathlib import Path
import numpy as np
from garment_skeleton import rig
from foot_identity import assignments
from leg_track import rasterizer
from moving_legs import estimate
from project_boot_clip import tile
from turn_boot import predict, blend
from project_boot_turn import build_body
from project_boot_facings import choose
from project_moving_boots import layers
from score_garment_skeleton import read, metrics, scores, appearance


def inputs(root, extra):
    meta = read(root / "poses.json")
    views = meta["views"]
    variants = [p for p in read(extra / "poses.json")["poses"] if p.startswith(("minus", "plus"))]
    poses = [p for p in meta["poses"] if p not in variants]
    for body in meta["bodies"]:
        for view in views:
            base = root / "renders" / body
            refs = [base / "reference/neutral" / view] + [
                extra / "renders" / body / "holdout" / p / view for p in variants
            ]
            dest = [base / "holdout" / p / view for p in poses]
            targets = np.stack([tile(d / "base.png")[..., 3] for d in dest])
            yield body, view, refs, dest, targets, list(meta["styles"])


def baselines(root, extra, only=None):
    template = dict(np.load(root / "template.npz"))
    draw = rasterizer(root / "leg.so")
    for body, view, refs, dest, targets, styles in inputs(root, extra):
        if only is not None and only != view:
            continue
        sources = [(rig(read(d / "joints.json"), 96), tile(d / "base.png")[..., 3]) for d in refs]
        indices = choose(sources, targets)
        paths = [estimate(template, draw, q, source, targets)["refined"] for q, source in sources]
        data = dict(indices=indices, initial=paths[0])
        for style in styles:
            options = []
            for ref, (q, _), points in zip(refs, sources, paths):
                art = tile(ref / (style + ".png"))
                options.append(np.stack([np.asarray(im) for im in layers(art, q, points)]))
            data[style] = np.stack(options)
        np.savez(root / (body + "-" + view + ".npz"), **data)
        print("Baseline", view, flush=True)


def reconstruct(root, extra, only=None):
    template = dict(np.load(root / "template.npz"))
    mesh = dict(np.load(root / "body.npz"))
    draw = rasterizer(root / "leg.so")
    for body, view, refs, dest, targets, styles in inputs(root, extra):
        if only is not None and only != view:
            continue
        ref = refs[0]
        q = rig(read(ref / "joints.json"), 96)
        source = tile(ref / "base.png")[..., 3]
        arts = {s: tile(ref / (s + ".png")) for s in styles}
        yaw, points, outputs = predict(template, mesh, draw, q, source, targets, arts)
        data = {"yaw": yaw, "points": points}
        for s, methods in outputs.items():
            for method, frames in methods.items():
                data[s + "_" + method] = np.stack([np.asarray(im) for im in frames])
        np.savez(root / ("turn-" + body + "-" + view + ".npz"), **data)
        print("Reconstructed", body, view, flush=True)


def foot_errors(points, truth):
    """Diagnostic only. Check both assignments of whole feet after prediction."""
    feet = points[:, 12:16].reshape(-1, 2, 2, 2)
    target = truth[:, 12:16].reshape(feet.shape)
    direct = np.linalg.norm(feet - target, axis=-1).mean((1, 2))
    swapped = np.linalg.norm(feet - target[:, :, ::-1], axis=-1).mean((1, 2))
    return dict(
        labeled=float(direct.mean()),
        unordered=float(np.minimum(direct, swapped).mean()),
        prefer_swap=np.flatnonzero(swapped < direct).tolist(),
    )


def quality(pred, truth):
    result = appearance(pred, truth)
    a, b = pred[..., 3].astype(float), truth[..., 3].astype(float)
    result["soft_iou"] = float(np.minimum(a, b).sum() / np.maximum(a, b).sum())
    return result


def motion(pred, truth):
    """Compare changes against the true changes. A frozen output still incurs error."""
    a = pred.astype(float) / 255
    b = truth.astype(float) / 255
    area = b.sum((1, 2))
    denom = np.maximum(1, (area[1:] + area[:-1]) * 0.5)
    change = np.abs(np.diff(a - b, axis=0)).sum((1, 2)) / denom

    def centroid(stack):
        grid = np.indices(stack.shape[1:]).reshape(2, -1).T
        return stack.reshape(len(stack), -1) @ grid / np.maximum(stack.sum((1, 2))[:, None], 1e-10)

    if (a.sum((1, 2)) == 0).any() or (area == 0).any():
        raise ValueError("Check empty masks before reporting centroid motion")
    residual = centroid(a) - centroid(b)
    return dict(
        alpha_change=change,
        velocity=np.linalg.norm(np.diff(residual, axis=0), axis=1),
        acceleration=np.linalg.norm(np.diff(residual, n=2, axis=0), axis=1),
    )


def summary(rows, sequences):
    result = scores(rows)
    for name in ("single", "three", "joints", "flow", "combined"):
        d = [r["iou"]["blend"] - r["iou"][name] for r in rows]
        result["vs_" + name] = dict(
            better=sum(x > 0 for x in d),
            worse=sum(x < 0 for x in d),
            worst=min(d),
            case=rows[np.argmin(d)]["case"],
        )
    result["appearance"] = {
        k: {
            m: float(np.mean([r["appearance"][k][m] for r in rows]))
            for m in ("boundary_f1", "premult_mae", "soft_iou")
        }
        for k in result["scores"]
    }
    result["motion"] = {
        k: {
            m: float(np.concatenate([s["motion"][k][m] for s in sequences]).mean())
            for m in ("alpha_change", "velocity", "acceleration")
        }
        for k in result["scores"]
    }
    return result


def report(root, extra, study):
    stamp = sha256()
    frozen = []
    for body, view, refs, dest, targets, styles in inputs(root, extra):
        clip = body + "-" + view
        with np.load(root / (clip + ".npz")) as f:
            old = dict(f)
        with np.load(root / ("turn-" + clip + ".npz")) as f:
            new = dict(f)
        # Blend only the original view and the reconstructed transfer, never the extras.
        for style in styles:
            new[style + "_blend"] = np.stack(
                [
                    np.asarray(blend(a, b))
                    for a, b in zip(old[style][0], new[style + "_combined"], strict=True)
                ]
            )
        for group in (old, new):
            for name in sorted(group):
                stamp.update(group[name].tobytes())
        labels = assignments(new["points"], old["initial"])
        frozen.append((body, view, dest, styles, old, new, labels))
    print("Frozen", stamp.hexdigest(), flush=True)
    rows = []
    sequences = []
    poses = read(root / "poses.json")["poses"]
    clips = {}
    for body, view, dest, styles, old, new, labels in frozen:
        yaw = np.array([poses[d.parent.name][-1] for d in dest])
        truth = np.stack([rig(read(d / "joints.json"), 96) for d in dest])

        def errors(points):
            dist = np.linalg.norm((points - truth)[:, 8:16], axis=-1).reshape(len(yaw), 4, 2)
            return dict(zip(("hip", "knee", "ankle", "toe"), dist.mean((0, 2)).tolist()))

        clip = body + "/" + view
        clips[clip] = dict(
            true=yaw.tolist(),
            estimated=new["yaw"].tolist(),
            yaw_mae=float(np.abs(yaw - new["yaw"]).mean()),
            single=errors(old["initial"]),
            predicted=errors(new["points"]),
            feet={name: foot_errors(p, truth) for name, p in labels.items()},
        )
        for style in styles:
            models = dict(single=old[style][0], three=old[style][old["indices"], np.arange(len(dest))])
            for k in ("joints", "flow", "combined", "blend"):
                models[k] = new[style + "_" + k]
            images = []
            for d in dest:
                with Image.open(d / (style + ".png")) as im:
                    images.append(np.asarray(im.convert("RGBA")))
            actual = np.stack(images)
            for i, d in enumerate(dest):
                rows.append(
                    dict(
                        case=f"{clip}/{d.parent.name}/{style}",
                        body=body,
                        view=view,
                        style=style,
                        clip=clip,
                        iou={
                            k: metrics(v[i, ..., 3] / 255, actual[i, ..., 3] / 255) for k, v in models.items()
                        },
                        appearance={k: quality(v[i], actual[i]) for k, v in models.items()},
                    )
                )
            sequences.append(
                dict(
                    clip=clip,
                    body=body,
                    view=view,
                    style=style,
                    motion={k: motion(v[..., 3], actual[..., 3]) for k, v in models.items()},
                )
            )
    result = summary(rows, sequences)
    result.update(
        frames=sum(len(c["true"]) for c in clips.values()), predictions=stamp.hexdigest(), pose=clips
    )
    for key in ("style", "view", "body", "clip"):
        result[key] = {
            v: summary([r for r in rows if r[key] == v], [s for s in sequences if s[key] == v])
            for v in sorted({r[key] for r in rows})
        }
    if study not in ("holdout", "confirm"):
        old = read(Path(f"docs/benchmarks/facings-{study}.json"))
        for k, m in (("initial", "single"), ("selected", "three")):
            if old["scores"][k] != result["scores"][m]:
                raise ValueError(f"{study} {m} baseline changed")
    files = [config(study)]
    if root != extra:
        files.append(config("facing"))
    files.extend(
        Path("scripts") / s
        for s in (
            "turn_pose.py",
            "foot_identity.py",
            "turn_boot.py",
            "export_turn_body.py",
            "score_boot_turn.py",
            "project_boot_turn.py",
            "moving_legs.py",
            "project_moving_boots.py",
            "project_boot_facings.py",
            "boot_overlap.py",
            "render_moving_legs.py",
            "score_moving_legs.py",
            "render_mpfb_clothes_expanded.py",
            "render_mpfb_clothes.py",
            "leg_track.py",
            "export_leg_template.py",
            "project_boot_clip.py",
            "leg_raster.cpp",
            "garment_skeleton.py",
            "project_garment.py",
            "score_garment_skeleton.py",
        )
    )
    result["hashes"] = {str(p): sha256(p.read_bytes()).hexdigest() for p in files}
    Path(f"docs/benchmarks/turn-{study}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(study, result["scores"], flush=True)


def config(name):
    prefix = "turn" if name in ("holdout", "confirm") else "moving"
    return Path(f"configs/blender-{prefix}-{name}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("control", "turn", "pivot", "holdout", "confirm"))
    args = parser.parse_args()
    if subprocess.check_output(["stat", "-f", "-c", "%T", "/tmp"], text=True).strip() != "tmpfs":
        raise RuntimeError("Need RAM-backed /tmp")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        main = Path(work) / "clip"
        extra = Path(work) / "facing"
        render(main, config(args.study))
        if args.study in ("turn", "control"):
            render(extra, config("facing"))
        else:
            extra = main
        build_body(main)
        reconstruct(main, extra)
        baselines(main, extra)
        report(main, extra, args.study)
