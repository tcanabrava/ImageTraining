"""Generate one equipment-only RGBA layer from a neutral garment and two body frames."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import shift

from garment_skeleton import PARTS, fit, rig, warp, head_shift

BOOT_MODES = ("split", "calibrated", "canonical", "route")


def premult(tile):
    a = np.asarray(tile, dtype=float) / 255
    a[:, :, :3] *= a[:, :, 3:]
    return a


def straight(placed):
    a = placed[..., 3:]
    rgb = placed[..., :3] / np.where(a > 0, a, 1)
    pixels = np.concatenate((rgb, a), axis=-1)
    return Image.fromarray(np.floor(np.clip(pixels, 0, 1) * 255 + 0.5).astype(np.uint8))


def project(source, target, art, category, *, joints=None, learned=None, boot_fit=None):
    if any(
        im.size != source.size or im.mode != "RGBA" for im in (source, target, art, learned) if im is not None
    ):
        raise ValueError("Expected aligned RGBA images")
    if boot_fit is not None and (category != "boots" or boot_fit not in BOOT_MODES):
        raise ValueError("Select a valid fit mode for boots only")
    if boot_fit == "route" and learned is None:
        raise ValueError("Boot routing requires a learned prediction")
    if boot_fit in ("calibrated", "canonical", "route") and source.size != (96, 96):
        raise ValueError("Boot calibration expects 96 x 96 body tiles")
    if category == "helmet":
        offset = head_shift(premult(source), premult(target))
        placed = shift(premult(art), (*offset[::-1], 0), order=0)
    else:
        if joints is None:
            raise ValueError("Supply the neutral body's 16 normalized joints")
        q = rig(joints, source.width)
        x, y = premult(source)[..., 3], premult(target)[..., 3]
        predicted = fit(x, y, q)
        if boot_fit:
            from boot_fit import calibrate, correct, canonical_correct, split_warp

            if boot_fit == "route":
                from boot_crossing import ambiguous

                model = calibrate()
                calibrated = correct(x, y, q, predicted, model)
                canonical = canonical_correct(x, y, q, predicted, model)
                if ambiguous(q, calibrated, canonical):
                    return learned.copy()
                return straight(split_warp(premult(art), q, calibrated))
            if boot_fit != "split":
                correction = correct if boot_fit == "calibrated" else canonical_correct
                predicted = correction(x, y, q, predicted, calibrate())
            placed = split_warp(premult(art), q, predicted)
        else:
            placed = warp(premult(art), q, predicted, category)
    if learned is not None:
        placed = (placed + premult(learned)) * 0.5
    return straight(placed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "art", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--category", choices=(*PARTS, "helmet"), required=True)
    parser.add_argument("--joints", type=Path)
    parser.add_argument(
        "--boot-fit",
        choices=BOOT_MODES,
        help="Independent boots, optionally calibrated on 96 px MakeClothes training bodies",
    )
    parser.add_argument(
        "--learned",
        type=Path,
        help="Aligned image prediction, used as fallback for route and averaged otherwise",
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
        boot_fit=args.boot_fit,
    )
    with args.output.open("xb") as f:
        result.save(f, format="PNG")
