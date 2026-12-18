"""Reproduce the boot baseline, then isolate the effects of landmarks and projection."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch

from boot_crossing import ambiguous
from boot_fit import ROOT, calibrate, correct, canonical_correct, split_warp
from equipment_fitter.data import rgba
from equipment_fitter.model import build_model
from equipment_fitter.tensors import conditioning, image_tensor
from garment_skeleton import fit, rig, warp
from project_garment import premult, straight
from score_garment_skeleton import appearance, read, metrics, scores

CHECKPOINT = ROOT / "expanded/training/last.pt"


def learned_model():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint["input_contract"] != "aligned-reference-rgba-v1":
        raise ValueError("Expected the image-only clothing model")
    model = build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def predict(model, source, target, art):
    inputs = conditioning(*map(image_tensor, (target, source, art)))
    prediction = model(inputs.unsqueeze(0)).sigmoid()[0]
    pixels = (prediction.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    pixels[pixels[..., 3] == 0, :3] = 0
    return Image.fromarray(pixels)


def summarize(rows):
    report = scores(rows)
    change = [r["iou"]["canonical"] - r["iou"]["corrected"] for r in rows]
    report["mirror_effect"] = dict(
        better=sum(x > 0 for x in change), worse=sum(x < 0 for x in change), worst=min(change)
    )
    for m in ("mixed", "unet", "split_mix"):
        delta = [r["iou"]["corrected_mix"] - r["iou"][m] for r in rows]
        report["versus_" + m] = dict(
            better=sum(x > 0 for x in delta),
            worse=sum(x < 0 for x in delta),
            worst=min(delta),
            case=rows[delta.index(min(delta))]["case"],
        )
    delta = [r["iou"]["route"] - r["iou"]["mixed"] for r in rows]
    report["route_vs_mixed"] = dict(
        better=sum(x > 0 for x in delta),
        worse=sum(x < 0 for x in delta),
        worst=min(delta),
        unet_layers=sum(r["fallback"] for r in rows),
    )
    report["appearance"] = {
        m: {k: mean(r["appearance"][m][k] for r in rows) for k in ("premult_mae", "boundary_f1")}
        for m in ("mixed", "corrected_mix", "route")
    }
    return report


def frozen_frames(root, meta, fresh):
    model = calibrate()
    bodies = meta["bodies"] if fresh else ("neutral", "slender")
    for body in bodies:
        base = root / "renders" / body
        for view in meta["views"]:
            ref = base / "reference/neutral" / view
            source = rgba(ref / "base.png")
            q = rig(read(ref / "joints.json"), 96)
            x = premult(source)[..., 3]
            for j, pose in enumerate(meta["poses"]["holdout"]):
                dest = base / "holdout" / pose / view
                target = rgba(dest / "base.png")
                y = premult(target)[..., 3]
                p = fit(x, y, q)
                corrected = correct(x, y, q, p, model)
                canonical = canonical_correct(x, y, q, p, model)
                yield body, view, pose, j, ref, dest, source, target, q, p, corrected, canonical


@torch.inference_mode()
def run(root=ROOT, *, fresh=False, mirror=False):
    torch.set_num_threads(1)
    meta = read(root / "poses.json")
    frames = list(frozen_frames(root, meta, fresh))
    stamp = sha256(np.stack([v[-3:-1] for v in frames]).tobytes()).hexdigest()
    canonical_stamp = sha256(np.stack([v[-1] for v in frames]).tobytes()).hexdigest()
    model = learned_model()
    print("Frozen joints", stamp, flush=True)
    rows = []
    errors = []
    rgb_rounding = 0
    for body, view, pose, j, ref, dest, source, target, q, p, c, canonical in frames:
        z = rig(read(dest / "joints.json"), 96)
        errors.append(np.linalg.norm((np.stack((p, c, canonical)) - z)[:, 10:16], axis=2).reshape(3, 3, 2))
        controls = {}
        for name, i in [("knee", 10), ("ankle", 12), ("toe", 14)]:
            v = p.copy()
            v[i : i + 2] = z[i : i + 2]
            controls[name] = v
        for style, spec in meta["styles"].items():
            if spec["category"] != "boots":
                continue
            art = rgba(ref / (style + ".png"))
            original = predict(model, source, target, art)
            if not fresh:
                sheet = rgba(ROOT / "expanded/evaluation/sheets" / body / view / style / "equipment.png")
                saved = sheet.crop((j * 96, 0, (j + 1) * 96, 96))
                error = np.abs(np.asarray(original, int) - np.asarray(saved, int))
                if error[..., 3].any() or error.max() > 1:
                    raise ValueError("Changed U-Net alpha or color beyond single-level rounding")
                rgb_rounding += int(np.count_nonzero(error))
                original = saved
            a = premult(art)
            net = premult(original)
            old = warp(a, q, p, "boots")
            projected = split_warp(a, q, c)
            oriented = split_warp(a[..., 3], q, canonical)
            split = split_warp(a[..., 3], q, p)
            calibrated = warp(a[..., 3], q, c, "boots")
            mixed = (net + old) * 0.5
            new = (net + projected) * 0.5
            fallback = ambiguous(q, c, canonical)
            routed = net if fallback else projected
            methods = dict(
                route=routed[..., 3],
                unet=net[..., 3],
                skin=old[..., 3],
                mixed=mixed[..., 3],
                split=split,
                calibrated=calibrated,
                calibrated_mix=(net[..., 3] + calibrated) * 0.5,
                split_mix=(net[..., 3] + split) * 0.5,
                corrected=projected[..., 3],
                corrected_mix=new[..., 3],
                canonical=oriented,
                canonical_mix=(net[..., 3] + oriented) * 0.5,
                oracle_split=split_warp(a[..., 3], q, z),
                oracle_skin=warp(a[..., 3], q, z, "boots"),
            )
            methods.update({name: warp(a[..., 3], q, v, "boots") for name, v in controls.items()})
            truth = rgba(dest / (style + ".png"))
            expected = premult(truth)[..., 3]
            rows.append(
                dict(
                    case=f"{body}/{view}/{pose}/{style}",
                    body=body,
                    fallback=bool(fallback),
                    pose=pose,
                    view=view,
                    style=style,
                    crossing="crossed" if (q[12, 0] - q[13, 0]) * (z[12, 0] - z[13, 0]) < 0 else "ordered",
                    iou={k: metrics(v, expected) for k, v in methods.items()},
                    appearance={
                        k: appearance(straight(m), truth)
                        for k, m in (("mixed", mixed), ("corrected_mix", new), ("route", routed))
                    },
                )
            )
    result = summarize(rows)
    if not fresh:
        result["rgb_rounding"] = rgb_rounding
        old = read(Path("docs/benchmarks/garment-skeleton.json"))["all"]["categories"]["boots"]
        for key in ("skin", "mixed", "unet", "oracle_skin"):
            if result["scores"][key] != old["scores"][key]:
                raise ValueError(f"{key} baseline changed")
    result.update(
        frames=len(frames),
        joints=stamp,
        canonical_joints=canonical_stamp,
        errors_px=np.mean(errors, axis=(0, 3)).tolist(),
    )
    for key in ("style", "view", "body", "pose", "crossing"):
        result[key] = {v: summarize([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    files = [
        CHECKPOINT,
        ROOT / "poses.json",
        *sorted(Path("scripts").glob("*boot_fit.py")),
        Path("scripts/boot_crossing.py"),
        Path("scripts/score_garment_skeleton.py"),
        Path("scripts/garment_skeleton.py"),
        Path("scripts/project_garment.py"),
    ]
    if fresh:
        files.append(Path("configs/blender-boot-mirror.json" if mirror else "configs/blender-boot-fit.json"))
    result["hashes"] = {str(path): sha256(path.read_bytes()).hexdigest() for path in files}
    suffix = "-mirror" if mirror else ("-confirm" if fresh else "")
    Path(f"docs/benchmarks/boot-fit{suffix}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["errors_px"], result["scores"], flush=True)


if __name__ == "__main__":
    run()
