"""Measure how far rigid 2D translation transfers an MPFB helmet across poses."""
import json
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageChops
import torch

from equipment_fitter.rgba_roundtrip import fidelity
from equipment_fitter.tensors import image_tensor

ROOT = Path("runs/mpfb-pose-pilot")
OUTPUT = ROOT / "head-translation"

def rgba(path):
    with Image.open(path) as image:
        return image.convert("RGBA")

def anchor(image):
    alpha = image.getchannel("A")
    _, top, _, _ = alpha.getbbox()
    left, _, right, _ = alpha.crop((0, top, image.width, top + 16)).getbbox()
    return (left + right) // 2, top

def translated(sprite, offset):
    image = Image.new("RGBA", sprite.size)
    image.paste(sprite, offset)
    return image

def oracle_offset(reference, target):
    # Maximize intersection of the binary masks over all translations.
    ref = np.asarray(reference.getchannel("A")) >= 128
    tgt = np.asarray(target.getchannel("A")) >= 128
    shape = tuple(a + b - 1 for a, b in zip(tgt.shape, ref.shape))
    target_fft = np.fft.rfft2(tgt, s=shape, axes=(0, 1))
    reversed_reference_fft = np.fft.rfft2(ref[::-1, ::-1], s=shape, axes=(0, 1))
    overlap = np.rint(np.fft.irfft2(target_fft * reversed_reference_fft, s=shape, axes=(0, 1)))
    offsets = [(int(x - ref.shape[1] + 1), int(y - ref.shape[0] + 1))
               for y, x in np.argwhere(overlap == overlap.max())]
    return min(offsets, key=lambda offset: (sum(map(abs, offset)), offset))

def measure():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    records = []
    with ZipFile(OUTPUT / "layer-review.zip", "w", ZIP_DEFLATED) as bundle:
        for rig in ("default", "game_engine"):
            directory = ROOT / rig
            for view in ("front", "side", "three-quarter"):
                neutral = directory / "neutral" / view
                reference_path = neutral / "equipment.png"
                reference = rgba(reference_path)
                x0, y0 = anchor(rgba(neutral / "base.png"))
                for pose in ("stride-left", "stride-right", "look-down"):
                    folder = directory / pose / view
                    base_path = folder / "base.png"
                    base = rgba(base_path)
                    target = rgba(folder / "equipment.png")
                    x, y = anchor(base)
                    offsets = {
                        "copy": (0, 0),
                        "head_translation": (x - x0, y - y0),
                        "target_mask_alignment": oracle_offset(reference, target),
                    }
                    dest = OUTPUT / rig / pose / view
                    dest.mkdir(parents=True, exist_ok=True)
                    prediction = translated(reference, offsets["head_translation"])
                    prediction.save(dest / "equipment.png")
                    composite = Image.alpha_composite(base, prediction)
                    composite.save(dest / "composite.png")
                    assert ImageChops.difference(
                        Image.alpha_composite(rgba(base_path), rgba(dest / "equipment.png")),
                        rgba(dest / "composite.png"),
                    ).getbbox(alpha_only=False) is None
                    for path, name in ((base_path, "base.png"), (folder / "equipment.png", "target.png"),
                                       (reference_path, "reference.png"), (dest / "equipment.png", "equipment.png"),
                                       (dest / "composite.png", "composite.png")):
                        bundle.write(path, dest.relative_to(OUTPUT) / name)
                    records.append({
                        "rig": rig, "pose": pose, "view": view, "offsets": offsets,
                        "scores": {name: fidelity([image_tensor(translated(reference, shift))],
                                                  [image_tensor(target)])
                                   for name, shift in offsets.items()},
                    })
    with ZipFile(OUTPUT / "layer-review.zip") as bundle:
        assert bundle.testzip() is None
    def summarize(rows):
        return {name: {metric: mean(row["scores"][name][metric] for row in rows)
                       for metric in ("alpha_iou", "soft_target_foreground_composite_mae")}
                for name in rows[0]["scores"]}
    report = {
        "scope": "One MPFB body and procedurally generated helmet, two rigs, three views per rig, neutral reference per view and rig, three scored poses per view.",
        "target_mask_alignment": "Diagnostic only; maximizes binary alpha overlap using the target helmet mask.",
        "means": summarize(records),
        "by_pose": {pose: summarize([row for row in records if row["pose"] == pose])
                    for pose in ("stride-left", "stride-right", "look-down")},
        "samples": records,
    }
    (OUTPUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")

if __name__ == "__main__":
    measure()
