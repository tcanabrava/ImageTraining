"""Fit the authored garments on train poses and score separately rendered poses."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageChops, ImageDraw
import torch

from equipment_fitter.data import load_dataset, rgba, save_json
from equipment_fitter.inference import infer
from equipment_fitter.rgba_roundtrip import fidelity
from equipment_fitter.tensors import image_tensor
from equipment_fitter.training import train

ROOT = Path(os.environ.get("MPFB_CLOTHES_RUN", "runs/mpfb-clothes-pilot"))
CONFIG = Path("configs/train-mpfb-clothes.json")
GARMENTS = ("boots", "pants", "jacket", "hat")
RENDERS = ROOT / "renders"


def sheet(paths, size):
    columns = 8
    rows = (len(paths) + columns - 1) // columns
    image = Image.new("RGBA", (size * columns, size * rows))
    frames = []
    for index, path in enumerate(paths):
        tile = rgba(path)
        minimum, maximum = tile.getchannel("A").getextrema()
        if tile.size != (size, size) or minimum != 0 or maximum < 128:
            raise ValueError(f"Expected a visible tile on a transparent {size}×{size} canvas: {path}")
        xy = ((index % columns) * size, (index // columns) * size)
        image.paste(tile, xy)
        frames.append({"xy": list(xy), "duration_ms": 100})
    return image, frames


def prepare_training(metadata):
    directory = ROOT / "training-inputs"
    directory.mkdir(exist_ok=True)
    size = metadata["size"]
    samples = []
    for view in metadata["views"]:
        inputs = [RENDERS / "reference" / "neutral" / view]
        inputs += [RENDERS / "train" / pose / view for pose in metadata["poses"]["train"]]
        base, layout = sheet([item / "base.png" for item in inputs], size)
        base_name = f"{view}-base.png"
        base.save(directory / base_name)
        for garment in GARMENTS:
            equipment, _ = sheet([item / f"{garment}.png" for item in inputs], size)
            equipment_name = f"{view}-{garment}.png"
            equipment.save(directory / equipment_name)
            samples.append({
                "id": f"{view}-{garment}", "design_id": f"mpfb-{garment}",
                "category": garment, "view": view, "base": base_name, "equipment": equipment_name,
                "reference_frame": 0, "frames": layout, "split": "train",
            })
    manifest = directory / "dataset.json"
    save_json(manifest, {"schema_version": 1, "frame_size": [size, size], "samples": samples})
    return manifest


def score_holdout(metadata, checkpoint, device, evaluation):
    size = metadata["size"]
    entries = {}
    prediction_count = 0
    evaluation.mkdir(exist_ok=True)
    bundle_path = evaluation / "layer-review.zip"
    with ZipFile(bundle_path, "w", ZIP_DEFLATED) as bundle:
        for view in metadata["views"]:
            neutral = RENDERS / "reference" / "neutral" / view
            poses = list(metadata["poses"]["holdout"])
            inputs = [RENDERS / "holdout" / pose / view for pose in poses]
            training = [RENDERS / "train" / pose / view for pose in metadata["poses"]["train"]]
            training_alpha = torch.stack([image_tensor(rgba(item / "base.png"))[3] for item in training])
            nearest = []
            for item in inputs:
                alpha = image_tensor(rgba(item / "base.png"))[3]
                index = int((training_alpha - alpha).abs().mean(dim=(1, 2)).argmin())
                nearest.append(training[index])
            base_sheet, layout = sheet([item / "base.png" for item in inputs], size)
            base_path = evaluation / f"{view}-base-sheet.png"
            layout_path = evaluation / f"{view}-layout.json"
            base_sheet.save(base_path)
            save_json(layout_path, {"frame_size": [size, size], "frames": layout})
            for garment in GARMENTS:
                reference_path = neutral / f"{garment}.png"
                reference = image_tensor(rgba(reference_path))
                predicted_path = evaluation / "sheets" / view / garment
                infer(checkpoint, base_path, reference_path, neutral / "base.png", layout_path,
                      predicted_path, device, alpha_mode="soft")
                equipment_sheet = rgba(predicted_path / "equipment.png")
                predictions, targets = [], []
                for item, pose, frame in zip(inputs, poses, layout):
                    x, y = frame["xy"]
                    equipment = equipment_sheet.crop((x, y, x + size, y + size))
                    target_path = item / f"{garment}.png"
                    predictions.append(image_tensor(equipment))
                    targets.append(image_tensor(rgba(target_path)))
                    dest = evaluation / "layers" / pose / view / garment
                    dest.mkdir(parents=True, exist_ok=True)
                    base = rgba(item / "base.png")
                    equipment.save(dest / "equipment.png")
                    Image.alpha_composite(base, equipment).save(dest / "composite.png")
                    recomposed = Image.alpha_composite(base, rgba(dest / "equipment.png"))
                    assert ImageChops.difference(recomposed, rgba(dest / "composite.png")).getbbox(alpha_only=False) is None
                    for path, name in ((item / "base.png", "base.png"), (target_path, "target.png"),
                                       (reference_path, "reference.png"), (dest / "equipment.png", "equipment.png"),
                                       (dest / "composite.png", "composite.png")):
                        bundle.write(path, dest.relative_to(evaluation / "layers") / name)
                    prediction_count += 1
                entries.setdefault(garment, {})[view] = {
                    "fitter": fidelity(predictions, targets),
                    "copy_reference": fidelity([reference] * len(targets), targets),
                    "nearest_training_pose": fidelity(
                        [image_tensor(rgba(item / f"{garment}.png")) for item in nearest], targets
                    ),
                }
    with ZipFile(bundle_path) as bundle:
        assert bundle.testzip() is None
    return entries, prediction_count


def summarize(views):
    return {method: {metric: mean(view[method][metric] for view in views)
                     for metric in ("alpha_iou", "soft_target_foreground_composite_mae")}
            for method in ("fitter", "copy_reference", "nearest_training_pose")}


def preview(metadata, evaluation):
    view = list(metadata["views"])[-1]
    pose = next(iter(metadata["poses"]["holdout"]))
    source = RENDERS / "holdout" / pose / view
    neutral = RENDERS / "reference" / "neutral" / view
    base = rgba(source / "base.png")
    cell = base.width * 2
    canvas = Image.new("RGB", (4 * cell + 96, 4 * cell + 40), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    for column, title in enumerate(("Base", "Copied reference", "Fitted layer", "Rendered target")):
        draw.text((96 + column * cell + 12, 12), title, fill="#233444")
    for row, garment in enumerate(GARMENTS):
        prediction = rgba(evaluation / "layers" / pose / view / garment / "equipment.png")
        overlays = (rgba(neutral / f"{garment}.png"), prediction, rgba(source / f"{garment}.png"))
        images = (base, *(Image.alpha_composite(base, item) for item in overlays))
        draw.text((12, 44 + row * cell + cell // 2), garment.capitalize(), fill="#233444")
        for column, image in enumerate(images):
            tile = image.resize((cell, cell), Image.Resampling.NEAREST)
            canvas.paste(tile, (96 + column * cell, 40 + row * cell), tile)
    canvas.save(evaluation / "preview.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path, help="Score an existing checkpoint using these renders.")
    parser.add_argument("--evaluation", default="holdout-evaluation")
    args = parser.parse_args()
    metadata = json.loads((ROOT / "poses.json").read_text())
    manifest = prepare_training(metadata)
    _, dataset = load_dataset(manifest)
    model_directory = ROOT / "training"
    checkpoint = args.checkpoint
    if checkpoint is None:
        train(manifest, CONFIG, model_directory, args.device)
        checkpoint = model_directory / "last.pt"
    evaluation = ROOT / args.evaluation
    entries, count = score_holdout(metadata, checkpoint, args.device, evaluation)
    report = {
        "scope": "One MPFB body and rig; four garment designs seen in training; held-out procedural poses at the two training camera angles.",
        "dataset": dataset,
        "training": torch.load(checkpoint, map_location="cpu", weights_only=True)["config"],
        "post_pose_clearance": metadata.get("post_pose_clearance", False),
        "training_poses": len(metadata["poses"]["train"]),
        "heldout_poses": len(metadata["poses"]["holdout"]),
        "heldout_layers": count,
        "nearest_training_pose": "Copy equipment from the training pose with lowest body alpha MAE in the same camera.",
        "garments": {name: {"mean": summarize(views.values()), "by_view": views}
                     for name, views in entries.items()},
        "macro_mean": summarize([view for views in entries.values() for view in views.values()]),
    }
    save_json(evaluation / "comparison.json", report)
    preview(metadata, evaluation)
    print(json.dumps(report["macro_mean"], indent=2), flush=True)


if __name__ == "__main__":
    main()
