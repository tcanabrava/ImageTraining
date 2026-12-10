"""Place a standalone footwear icon using only the lower-body silhouette."""
import argparse
import json
from itertools import groupby
from pathlib import Path

import torch
from PIL import Image

from .data import asset_path, frame, rgba, save_json
from .rgba_roundtrip import fidelity
from .tensors import image_tensor


def place_icon(body, icon):
    alpha = body.getchannel("A")
    bounds = alpha.getbbox()
    icon_bounds = icon.getchannel("A").getbbox()
    result = Image.new("RGBA", body.size)
    if bounds is None or icon_bounds is None:
        return result

    # A contiguous run in the lowest seven rows represents one visible foot.
    left, top, right, bottom = bounds
    strip = alpha.crop((left, max(top, bottom - 7), right, bottom))
    spans = []
    for visible, columns in groupby(range(strip.width), lambda x: strip.crop((x, 0, x + 1, strip.height)).getbbox() is not None):
        columns = list(columns)
        if visible and len(columns) >= 2:
            spans.append((columns[0] + left, columns[-1] + left + 1))
    spans = sorted(sorted(spans, key=lambda span: span[1] - span[0], reverse=True)[:2])

    item = icon.crop(icon_bounds)
    # A fully transparent gutter distinguishes two side-by-side icons.
    alpha_item = item.getchannel("A")
    pieces = []
    for visible, xs in groupby(range(item.width), lambda x: alpha_item.crop((x, 0, x + 1, item.height)).getbbox() is not None):
        xs = list(xs)
        if visible:
            piece = item.crop((xs[0], 0, xs[-1] + 1, item.height))
            pieces.append(piece.crop(piece.getchannel("A").getbbox()))
    items = pieces if len(pieces) == len(spans) == 2 else [max(pieces, key=lambda piece: piece.width)] * len(spans)
    for (x0, x1), shoe in zip(spans, items):
        foot = alpha.crop((x0, max(top, bottom - 7), x1, bottom)).getbbox()
        sole = max(top, bottom - 7) + foot[3]
        scale = min((x1 - x0 + 1) / shoe.width, 12 / shoe.height)
        width = max(1, round(shoe.width * scale))
        height = max(1, round(shoe.height * scale))
        shoe = shoe.resize((width, height), Image.Resampling.NEAREST)
        result.alpha_composite(shoe, ((x0 + x1 - width) // 2, max(0, sole - height)))
    return result


def measure_workflow(manifest, output):
    torch.set_num_threads(4)
    root = manifest.parent
    doc = json.loads(manifest.read_text())
    output.mkdir()
    predictions, targets = [], []
    samples = {}
    for sample in doc["samples"]:
        body = rgba(asset_path(root, sample["base"]))
        target = rgba(asset_path(root, sample["equipment"]))
        icon = rgba(asset_path(root, sample["reference"]["image"]))
        sheet = Image.new("RGBA", body.size)
        items, truths = [], []
        for index, tile in enumerate(sample["frames"]):
            equipment = place_icon(frame(body, sample, index, doc["frame_size"]), icon)
            sheet.paste(equipment, tuple(tile["xy"]))
            if index != sample["reference_frame"]:
                items.append(image_tensor(equipment))
                truths.append(image_tensor(frame(target, sample, index, doc["frame_size"])))
        sheet.save(output / f"{sample['id']}.png")
        samples[sample["id"]] = fidelity(items, truths)
        predictions.extend(items)
        targets.extend(truths)
    report = {"scope": "Provisional workflow check on unreviewed targets", "pooled": fidelity(predictions, targets),
              "empty_frames": sum(not (tile[3] >= .5).any().item() for tile in predictions), "samples": samples}
    save_json(output / "comparison.json", report)
    print(json.dumps(report["pooled"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    measure_workflow(args.workflow_manifest, args.output)
