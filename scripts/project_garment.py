"""Generate one equipment-only RGBA layer from a neutral garment and two body frames."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import shift

from garment_skeleton import PARTS, fit, rig, warp, head_shift


def premult(tile):
    a = np.asarray(tile, dtype=float) / 255
    a[:, :, :3] *= a[:, :, 3:]
    return a


def project(source, target, art, category, *, joints=None, learned=None):
    if any(
        im.size != source.size or im.mode != "RGBA" for im in (source, target, art, learned) if im is not None
    ):
        raise ValueError("Expected aligned RGBA images")
    if category == "helmet":
        offset = head_shift(premult(source), premult(target))
        placed = shift(premult(art), (*offset[::-1], 0), order=0)
    else:
        if joints is None:
            raise ValueError("Supply the neutral body's 16 normalized joints")
        q = rig(joints, source.width)
        predicted = fit(premult(source)[..., 3], premult(target)[..., 3], q)
        placed = warp(premult(art), q, predicted, category)
    if learned is not None:
        placed = (placed + premult(learned)) * 0.5
    a = placed[..., 3:]
    placed[..., :3] /= np.where(a > 0, a, 1)
    return Image.fromarray(np.floor(np.clip(placed, 0, 1) * 255 + 0.5).astype(np.uint8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "art", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--category", choices=(*PARTS, "helmet"), required=True)
    parser.add_argument("--joints", type=Path)
    parser.add_argument(
        "--learned", type=Path, help="Optional aligned image-only model prediction to average"
    )
    args = parser.parse_args()

    def load(path):
        with Image.open(path) as im:
            if "A" not in im.getbands() and "transparency" not in im.info:
                raise ValueError(f"{path} lacks alpha")
            return im.convert("RGBA")

    result = project(
        load(args.source),
        load(args.target),
        load(args.art),
        args.category,
        joints=json.loads(args.joints.read_text()) if args.joints else None,
        learned=load(args.learned) if args.learned else None,
    )
    with args.output.open("xb") as f:
        result.save(f, format="PNG")
