"""Pack exact side masks and keypoints into an offline clip viewer."""

import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image

from garment_skeleton import rig
from score_garment_skeleton import read


def spans(mask):
    """Three bytes per horizontal run. The first byte also encodes side."""
    # Adjacent colors have no intervening zero. Encode each class separately.
    runs = []
    for label in (1, 2):
        y, x = np.where(np.diff(np.pad(mask == label, ((0, 0), (1, 1))), axis=1))
        runs.append(np.column_stack((y[::2] + (label - 1) * 96, x.reshape(-1, 2))))
    return base64.b64encode(np.concatenate(runs).astype(np.uint8).tobytes()).decode()


def clips(frozen, *, points=("guarded", "shade", "relit"), labels=("guarded", "both", "relit_both")):
    results = {}
    for name, dest, models, masks in frozen:
        items = []
        for i, d in enumerate(dest):
            tracks = [
                rig(read(d / "joints.json"), 96),
                *[models[k][i] for k in points],
            ]
            layers = {}
            for style, group in masks.items():
                with Image.open(d / (style + ".png")) as im:
                    a = np.asarray(im.convert("RGBA"))
                actual = np.where(a[..., 3] < 128, 0, np.where(a[..., 0] > a[..., 2], 1, 2))
                layers[style] = [
                    spans(actual),
                    *[spans(group[k][i]) for k in labels],
                ]
            items.append(
                dict(name=d.parent.name, legs=[p[10:16].round(2).tolist() for p in tracks], layers=layers)
            )
        results[name] = items
    return results


def write(studies, *, refinement=False):
    output = Path("runs") / ("foot-refinement" if refinement else "leg-shading") / "review.html"
    output.parent.mkdir(exist_ok=True, parents=True)
    page = Path("scripts/leg_shading.html").read_text()
    page = page.replace("REFINEMENT", json.dumps(refinement))
    output.write_text(
        page.replace("PAYLOAD", json.dumps(studies, separators=(",", ":")).replace("<", "\\u003c"))
    )
    print(output)
