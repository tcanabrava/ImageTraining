"""Train and evaluate on an expanded, split-isolated MakeClothes benchmark."""
import argparse
import json
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageChops
import torch

from equipment_fitter.data import load_dataset, rgba, save_json
from equipment_fitter.inference import infer
from equipment_fitter.rgba_roundtrip import fidelity
from equipment_fitter.tensors import image_tensor
from equipment_fitter.training import train
from train_mpfb_clothes import sheet

ROOT = Path("runs/mpfb-clothes-expanded")


def add_joints(frames, directories):
    for frame, directory in zip(frames, directories):
        frame["joints"] = json.loads((directory / "joints.json").read_text())


def batch_paths(root, metadata, body, view, subset):
    renders = root / "renders"
    neutral = renders / body / "reference" / "neutral" / view
    paths = [renders / body / subset / pose / view for pose in metadata["poses"][subset]]
    return neutral, paths


def prepare_training(root, metadata, train_bodies):
    directory = root / "training-inputs"
    directory.mkdir(exist_ok=True)
    size = metadata["size"]
    samples = []
    for body in train_bodies:
        for view in metadata["views"]:
            reference, targets = batch_paths(root, metadata, body, view, "train")
            inputs = [reference, *targets]
            base, layout = sheet([item / "base.png" for item in inputs], size)
            add_joints(layout, inputs)
            base_file = f"{body}-{view}-base.png"
            base.save(directory / base_file)
            for style, spec in metadata["styles"].items():
                if spec["split"] != "train":
                    continue
                identifier = f"{body}-{view}-{style}"
                equipment, _ = sheet([item / f"{style}.png" for item in inputs], size)
                equipment_file = f"{identifier}.png"
                equipment.save(directory / equipment_file)
                samples.append({
                    "id": identifier, "design_id": style, "category": spec["category"],
                    "view": view, "base": base_file, "equipment": equipment_file,
                    "reference_frame": 0, "frames": layout, "split": "train",
                })
    manifest = directory / "dataset.json"
    save_json(manifest, {"schema_version": 1, "frame_size": [size, size], "samples": samples})
    return manifest


def translate_from_anchor(reference, source, target, category):
    positions = [json.loads((path / "anchors.json").read_text())[category] for path in (source, target)]
    offset = tuple(round((b - a) * length) for a, b, length in zip(*positions, reference.size))
    result = Image.new("RGBA", reference.size)
    result.paste(reference, offset)
    return result


def score(root, metadata, checkpoint, device, destination, train_bodies, evaluation_bodies):
    destination.mkdir(parents=True, exist_ok=True)
    size = metadata["size"]
    records = []
    bundle_path = destination / "layer-review.zip"
    with ZipFile(bundle_path, "w", ZIP_DEFLATED) as bundle:
        for body in evaluation_bodies:
            for view in metadata["views"]:
                reference, targets = batch_paths(root, metadata, body, view, "holdout")
                base, frames = sheet([item / "base.png" for item in targets], size)
                add_joints(frames, targets)
                stem = f"{body}-{view}"
                base_path = destination / f"{stem}-base.png"
                layout_path = destination / f"{stem}-layout.json"
                base.save(base_path)
                save_json(layout_path, {
                    "frame_size": [size, size], "frames": frames,
                    "reference_joints": json.loads((reference / "joints.json").read_text()),
                })
                training_paths = [
                    item for train_body in train_bodies
                    for item in batch_paths(root, metadata, train_body, view, "train")[1]
                ]
                training_alpha = torch.stack([image_tensor(rgba(item / "base.png"))[3] for item in training_paths])
                chosen = []
                for item in targets:
                    alpha = image_tensor(rgba(item / "base.png"))[3]
                    index = int((training_alpha - alpha).abs().mean(dim=(1, 2)).argmin())
                    chosen.append(training_paths[index])
                for style, spec in metadata["styles"].items():
                    group = f'{"seen" if body in train_bodies else "new"}_body_{spec["split"]}_design'
                    reference_path = reference / f"{style}.png"
                    result = destination / "sheets" / body / view / style
                    infer(checkpoint, base_path, reference_path, reference / "base.png", layout_path,
                          result, device, alpha_mode="soft")
                    output = rgba(result / "equipment.png")
                    targets_tensor, predictions = [], []
                    for item, frame in zip(targets, frames):
                        x, y = frame["xy"]
                        outfit = output.crop((x, y, x + size, y + size))
                        target_path = item / f"{style}.png"
                        targets_tensor.append(image_tensor(rgba(target_path)))
                        predictions.append(image_tensor(outfit))
                        entry = destination / "review" / body / item.parent.name / view / style
                        entry.mkdir(parents=True, exist_ok=True)
                        base_tile = rgba(item / "base.png")
                        outfit.save(entry / "equipment.png")
                        Image.alpha_composite(base_tile, outfit).save(entry / "composite.png")
                        recomposed = Image.alpha_composite(base_tile, rgba(entry / "equipment.png"))
                        assert ImageChops.difference(
                            recomposed, rgba(entry / "composite.png")
                        ).getbbox(alpha_only=False) is None
                        for path, name in ((item / "base.png", "base.png"), (target_path, "target.png"),
                                           (reference_path, "reference.png"),
                                           (entry / "equipment.png", "equipment.png"),
                                           (entry / "composite.png", "composite.png")):
                            bundle.write(path, entry.relative_to(destination / "review") / name)
                    reference_sprite = rgba(reference_path)
                    ref_tensor = image_tensor(reference_sprite)
                    comparison = {
                        "fitter": fidelity(predictions, targets_tensor),
                        "copy_reference": fidelity([ref_tensor] * len(targets_tensor), targets_tensor),
                    }
                    if spec["split"] == "train":
                        nearest = [image_tensor(rgba(item / f"{style}.png")) for item in chosen]
                        comparison["nearest_training_pose"] = fidelity(nearest, targets_tensor)
                    if (reference / "anchors.json").is_file():
                        translated = [image_tensor(translate_from_anchor(reference_sprite, reference, item, spec["category"]))
                                      for item in targets]
                        comparison["projected_anchor_translation"] = fidelity(translated, targets_tensor)
                    records.append({
                        "group": group, "body": body, "view": view, "style": style,
                        "category": spec["category"], "scores": comparison,
                    })
    with ZipFile(bundle_path) as bundle:
        assert bundle.testzip() is None
    return records


def means(rows):
    methods = sorted({method for row in rows for method in row["scores"]})
    return {
        method: {
            metric: mean(row["scores"][method][metric] for row in rows if method in row["scores"])
            for metric in ("alpha_iou", "soft_target_foreground_composite_mae", "boundary_f1")
        }
        for method in methods
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train-mpfb-clothes.json"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--name", default="expanded")
    args = parser.parse_args()
    metadata = json.loads((args.root / "poses.json").read_text())
    train_bodies = metadata.get("train_bodies", ["neutral", "stocky"])
    evaluation_bodies = metadata.get("evaluation_bodies", ["neutral", "slender"])
    manifest_path = args.root / "training-inputs" / "dataset.json"
    if not manifest_path.is_file():
        manifest_path = prepare_training(args.root, metadata, train_bodies)
    _, dataset = load_dataset(manifest_path)
    run = args.root / args.name
    checkpoint = args.checkpoint
    if checkpoint is None:
        train(manifest_path, args.config, run / "training", args.device)
        checkpoint = run / "training" / "last.pt"
    scores = score(args.root, metadata, checkpoint, args.device, run / "evaluation", train_bodies, evaluation_bodies)
    summary = {
        group: means([row for row in scores if row["group"] == group])
        for group in sorted({row["group"] for row in scores})
    }
    report = {
        "dataset": dataset,
        "training": torch.load(checkpoint, map_location="cpu", weights_only=True)["config"],
        "train_bodies": train_bodies,
        "heldout_body": next((body for body in evaluation_bodies if body not in train_bodies), None),
        "train_styles": [name for name, spec in metadata["styles"].items() if spec["split"] == "train"],
        "heldout_styles": [name for name, spec in metadata["styles"].items() if spec["split"] == "holdout"],
        "training_poses": list(metadata["poses"]["train"]),
        "heldout_poses": list(metadata["poses"]["holdout"]),
        "groups": summary,
        "samples": scores,
    }
    save_json(run / "evaluation" / "comparison.json", report)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
