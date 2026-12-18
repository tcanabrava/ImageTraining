"""Measure reference-only skinning against saved image-only predictions and joint controls."""

import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from scipy.ndimage import shift, binary_erosion

from garment_skeleton import fit, rig, warp, head_shift
from project_garment import premult, project


def appearance(pred, target):
    a, b = premult(pred), premult(target)
    x, y = a[..., 3] >= 0.5, b[..., 3] >= 0.5
    boundary = lambda mask: mask & ~binary_erosion(mask, structure=np.ones((3, 3)))
    ex, ey = boundary(x), boundary(y)
    # Normalize by target foreground so missing pixels and spill both count.
    error = abs(a[..., :3] - b[..., :3]).sum() / (3 * b[..., 3].sum())
    return dict(
        boundary_f1=float(2 * (ex & ey).sum() / max(1, ex.sum() + ey.sum())), premult_mae=float(error)
    )


ROOT = Path("runs/mpfb-clothes-expanded")


def alpha(path):
    with Image.open(path) as im:
        return np.asarray(im.getchannel("A"), dtype=float) / 255


def metrics(a, b):
    if a.shape != b.shape:
        raise ValueError("Mismatched masks")
    x, y = a >= 0.5, b >= 0.5
    union = (x | y).sum()
    return float((x & y).sum() / union) if union else 1.0


def scores(rows):
    results = {}
    for m in sorted(set.intersection(*(set(r["iou"]) for r in rows))):
        vals = [r["iou"][m] for r in rows]
        results[m] = dict(
            iou=mean(vals), misses=sum(x == 0 for x in vals), below10=sum(x < 0.1 for x in vals)
        )
    return dict(layers=len(rows), scores=results)


def read(path):
    return json.loads(path.read_text())


def benchmark():
    meta = read(ROOT / "poses.json")
    results = ROOT / "expanded/evaluation"
    n = meta["size"]
    frames = []
    for body in ("neutral", "slender"):
        for view in meta["views"]:
            base = ROOT / "renders" / body
            source = base / "reference/neutral" / view
            q = rig(read(source / "joints.json"), n)
            x = alpha(source / "base.png")
            for j, pose in enumerate(meta["poses"]["holdout"]):
                dest = base / "holdout" / pose / view
                y = alpha(dest / "base.png")
                predicted = fit(x, y, q)
                frames.append((body, view, pose, j, source, dest, q, predicted, head_shift(x, y)))
    stamp = sha256(np.stack([v[-2] for v in frames]).tobytes()).hexdigest()
    rows = []
    errors = []
    for body, view, pose, j, source, dest, q, predicted, head in frames:
        oracle = rig(read(dest / "joints.json"), n)
        errors.append(np.linalg.norm(np.stack((q, predicted))[:, :16] - oracle[:16], axis=-1))
        for style, spec in meta["styles"].items():
            category = spec["category"]
            art = alpha(source / (style + ".png"))
            original = alpha(results / "sheets" / body / view / style / "equipment.png")[
                :, j * n : (j + 1) * n
            ]
            skin = warp(art, q, predicted, category)
            joint = warp(art, q, oracle, category)
            methods = dict(
                copy=art,
                unet=original,
                skin=skin,
                oracle_skin=joint,
                static_mix=(original + art) * 0.5,
                mixed=(original + skin) * 0.5,
            )
            if category == "hat":
                methods["patch"] = shift(art, head[::-1], order=0)

            def rgba(path):
                with Image.open(path) as im:
                    return im.convert("RGBA")

            model = rgba(results / "sheets" / body / view / style / "equipment.png").crop(
                (j * n, 0, (j + 1) * n, n)
            )
            mixed = project(
                rgba(source / "base.png"),
                rgba(dest / "base.png"),
                rgba(source / (style + ".png")),
                category,
                joints=read(source / "joints.json"),
                learned=model,
            )
            if not np.array_equal(np.array(mixed.getchannel("A")) >= 128, methods["mixed"] >= 0.5):
                raise ValueError("Export changed mixed silhouette")
            target_rgba = rgba(dest / (style + ".png"))
            target = alpha(dest / (style + ".png"))
            rows.append(
                dict(
                    style=style,
                    category=category,
                    view=view,
                    pose=pose,
                    body=body,
                    new=body == "slender" and spec["split"] == "holdout",
                    iou={k: metrics(v, target) for k, v in methods.items()},
                    appearance={
                        k: appearance(im, target_rgba) for k, im in {"unet": model, "mixed": mixed}.items()
                    },
                )
            )

    def subset(group):
        summary = scores(group)
        delta = [r["iou"]["mixed"] - r["iou"]["unet"] for r in group]
        summary["versus_unet"] = dict(
            better=sum(x > 0 for x in delta), worse=sum(x < 0 for x in delta), worst=min(delta)
        )
        summary["appearance"] = {
            m: {k: mean(r["appearance"][m][k] for r in group) for k in ("premult_mae", "boundary_f1")}
            for m in ("unet", "mixed")
        }
        summary["categories"] = {
            c: scores([r for r in group if r["category"] == c])
            for c in sorted({r["category"] for r in group})
        }
        return summary

    report = dict(
        joints_sha256=stamp,
        frames=len(frames),
        joint_error_px=np.mean(errors, axis=(0, 2)).tolist(),
        all=subset(rows),
        novel=subset([r for r in rows if r["new"]]),
        views={v: scores([r for r in rows if r["view"] == v]) for v in meta["views"]},
        poses={v: scores([r for r in rows if r["pose"] == v]) for v in meta["poses"]["holdout"]},
    )
    for s in ("all", "novel"):
        for name, value in [("all", report[s]), *report[s]["categories"].items()]:
            print(s, name, {k: round(v["iou"] * 100, 2) for k, v in value["scores"].items()})
    print(report["joint_error_px"])
    Path("docs/benchmarks/garment-skeleton.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    benchmark()
