"""Test the frozen prop U-Net on the expanded game equipment collection."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from PIL import Image

from equipment_fitter.inference import infer
from measure_mpfb_equipment_variations import ROOT, match_key, silhouette_iou


CHECKPOINT = Path("runs/mpfb-props-pilot/fitted/training/last.pt")
FRAME_SIZE = 96
METHODS = ("static_reference", "frozen_unet", "rig_projection_depth")


def small_image(path):
    with Image.open(path) as image:
        return image.convert("RGBA").resize((FRAME_SIZE, FRAME_SIZE), Image.Resampling.LANCZOS)


def probe_group(root, evaluated, checkpoint, reference, tests, work):
    work.mkdir(parents=True)
    neutral = root / reference["folder"]
    reference_body = work / "reference-base.png"
    reference_path = work / "reference.png"
    small_image(neutral.parent / "base.png").save(reference_body)
    reference_image = small_image(neutral / "unoccluded.png")
    reference_image.save(reference_path)
    # Use the normal inference entry point with the checkpoint's original
    # frame dimensions and an aligned, same-design neutral reference.
    frames = [{"xy": [index * FRAME_SIZE, 0], "duration_ms": 100} for index in range(len(tests))]
    sheet = Image.new("RGBA", (len(tests) * FRAME_SIZE, FRAME_SIZE))
    for row, frame in zip(tests, frames):
        sheet.paste(small_image((root / row["folder"]).parent / "base.png"), tuple(frame["xy"]))
    base = work / "base.png"
    sheet.save(base)
    layout = work / "layout.json"
    layout.write_text(json.dumps({"frame_size": [FRAME_SIZE, FRAME_SIZE], "frames": frames}))
    output = work / "inference"
    report = infer(checkpoint, base, reference_path, reference_body, layout, output,
                   requested_device="cpu", alpha_mode="soft")
    with Image.open(output / "equipment.png") as predictions:
        scored = []
        for row, frame in zip(tests, frames):
            folder = evaluated / "layers" / row["folder"]
            x, y = frame["xy"]
            prediction = predictions.crop((x, y, x + FRAME_SIZE, y + FRAME_SIZE))
            target = small_image(folder / "target.png")
            projected = small_image(folder / "equipment.png")
            scored.append({**{key: row[key] for key in ("name", "category", "body", "view", "pose")},
                           "static_reference": silhouette_iou(reference_image, target),
                           "frozen_unet": silhouette_iou(prediction, target),
                           "rig_projection_depth": silhouette_iou(projected, target)})
    return report["checkpoint_step"], scored


def stats(rows):
    return {"frames": len(rows),
            **{name: round(mean(row[name] for row in rows), 6) for name in METHODS},
            "at_least_90": {name: sum(row[name] >= 0.90 for row in rows) for name in METHODS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renders", type=Path, default=ROOT)
    parser.add_argument("--evaluation", type=Path, help="Layer evaluation made by the geometry scorer.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    root = args.renders
    evaluated = args.evaluation or root / "evaluation"
    output = root / "checkpoint-probe"
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "frames.json").read_text())
    neutral, tests = {}, defaultdict(list)
    for row in manifest["frames"]:
        if not row["reference"]:
            tests[match_key(row)].append(row)
        elif row["pose"] == "neutral":
            neutral[match_key(row)] = row

    scored = []
    with TemporaryDirectory(dir=output) as directory:
        for key, group in tests.items():
            checkpoint_step, scores = probe_group(root, evaluated, args.checkpoint, neutral[key], group,
                                                  Path(directory).joinpath(*key))
            scored.extend(scores)
    by_category, by_design = defaultdict(list), defaultdict(list)
    for row in scored:
        by_category[row["category"]].append(row)
        by_design[row["name"]].append(row)
    summary = {"canvas": FRAME_SIZE, "checkpoint": str(args.checkpoint), "checkpoint_step": checkpoint_step,
               "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
               "reference": "Unoccluded neutral equipment and clean neutral body from the same body and view.",
               "metric": "Mean per-frame visible alpha IoU at alpha >= 128 after resizing inputs and targets.",
               "overall": stats(scored),
               "by_category": {key: stats(group) for key, group in by_category.items()},
               "by_design": {key: stats(group) for key, group in by_design.items()}}
    (output / "frames.json").write_text(json.dumps(scored, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"overall": summary["overall"], "by_category": summary["by_category"]}, indent=2))


if __name__ == "__main__":
    main()
