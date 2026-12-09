"""Export paired RGBA editing examples for the Qwen-Image-2.1 experiment."""

import argparse
import shutil
import tempfile
from pathlib import Path

from PIL import Image

from .data import asset_path, frame, load_dataset, reference_pair, require_development, rgba, save_json, scored_indices

SCALE = 4
PROMPT = (
    "Fit the equipment from the second image to the pose and facing direction of the character in the first image. "
    "Keep the equipment design and pixel-art colors. Output only the fitted equipment on a transparent background."
)


def save_tile(tile, path, *, center=False):
    canvas = Image.new("RGBA", tile.size)
    if center:
        box = tile.getchannel("A").getbbox()
        if box is None:
            raise ValueError("Equipment reference is empty")
        tile = tile.crop(box)
        position = ((canvas.width - tile.width) // 2, (canvas.height - tile.height) // 2)
    else:
        position = (0, 0)
    canvas.alpha_composite(tile, position)
    canvas.resize((canvas.width * SCALE, canvas.height * SCALE), Image.Resampling.NEAREST).save(path)


def export(manifest, output):
    document, dataset = load_dataset(manifest)
    require_development(document)
    if not all(dataset["target_frames"][split] for split in ("train", "val")):
        raise ValueError("The paired editing experiment requires eligible training and validation targets")
    if output.exists():
        raise ValueError("Choose a new editing dataset directory")

    size = document["frame_size"]
    working_size = [dimension * SCALE for dimension in size]
    if any(dimension % 32 for dimension in working_size):
        raise ValueError("Working dimensions must be divisible by 32")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "val": []}
    sources = {}
    with tempfile.TemporaryDirectory(prefix=".qwen-edit-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        for sample in document["samples"]:
            split, name = sample["split"], sample["id"]
            base = rgba(asset_path(manifest.parent, sample["base"]))
            equipment = rgba(asset_path(manifest.parent, sample["equipment"]))
            indices = scored_indices(equipment, sample, size)
            if not indices:
                continue
            relative = Path(split) / name
            folder = staging / relative
            folder.mkdir(parents=True)
            reference = reference_pair(manifest.parent, sample, size, base=base, equipment=equipment)[0]
            save_tile(reference, folder / "reference.png", center=True)
            source = sample.get("reference")
            sources[name] = source["kind"] if source else "frame_derived"
            if source:
                shutil.copyfile(asset_path(manifest.parent, source["provenance"]), folder / "reference-source.json")
            for index in indices:
                body = f"{index:04d}-body.png"
                target = f"{index:04d}-target.png"
                save_tile(frame(base, sample, index, size), folder / body)
                save_tile(frame(equipment, sample, index, size), folder / target)
                rows[split].append({
                    "image": (relative / target).as_posix(),
                    "edit_image": [(relative / body).as_posix(), (relative / "reference.png").as_posix()],
                    "prompt": PROMPT, "sample_id": name, "design_id": sample["design_id"], "frame_index": index,
                })
        for split, examples in rows.items():
            save_json(staging / f"{split}.json", examples)
        save_json(staging / "provenance.json", {
            "dataset": dataset, "frame_size": size, "working_size": working_size,
            "examples": {split: len(examples) for split, examples in rows.items()},
            "reference_sources": sources, "edit_image_order": ["target_body", "centered_equipment_reference"],
        })
        credits = manifest.parent / "CREDITS.csv"
        if credits.is_file():
            shutil.copyfile(credits, staging / "CREDITS.csv")
        staging.rename(output)
    return {split: len(examples) for split, examples in rows.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(export(args.manifest, args.output))
