"""Measure body-derived placement on the provisional single-icon workflow."""
import argparse
import io
import json
import tarfile
from pathlib import Path

import torch
from PIL import Image

from .canonical import attachment_mask, canonical_conditioning
from .data import asset_path, frame, rgba, save_json
from .model import build_model
from .rgba_roundtrip import fidelity
from .tensors import image_tensor


@torch.inference_mode()
def measure(manifest, checkpoints, predictions, output):
    torch.set_num_threads(4)
    document = json.loads(manifest.read_text())
    root = manifest.parent
    models = {}
    for mode, checkpoint in checkpoints.items():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"].get("attachment", "none") != mode:
            raise ValueError(f"Incorrect attachment mode for {checkpoint}")
        model = build_model(state["config"]).eval()
        model.load_state_dict(state["model"])
        models[mode] = model

    targets, masks, sample_ids = [], [], []
    variants = {name: [] for name in (
        "canonical_none", "canonical_none_clipped", "canonical_feet",
        "frozen", "frozen_clipped", "lora", "lora_clipped",
    )}
    with tarfile.open(predictions) as archive:
        for sample in document["samples"]:
            size = document["frame_size"]
            name = sample["id"]
            body = rgba(asset_path(root, sample["base"]))
            target = rgba(asset_path(root, sample["equipment"]))
            icon = image_tensor(rgba(asset_path(root, sample["reference"]["image"])))
            for index in range(len(sample["frames"])):
                if index == sample["reference_frame"]:
                    continue
                pose = image_tensor(frame(body, sample, index, size))
                mask = attachment_mask(pose, "feet")
                masks.append(mask[0].bool())
                targets.append(image_tensor(frame(target, sample, index, size)))
                sample_ids.append(name)
                for mode, model in models.items():
                    result = model(canonical_conditioning(pose, icon, mode)[None])[0].sigmoid()
                    variants[f"canonical_{mode}"].append(result)
                    if mode == "none":
                        variants["canonical_none_clipped"].append(result * mask)
                for variant in ("frozen", "lora"):
                    member = archive.extractfile(f"{variant}/{name}/{index:04d}.png")
                    with Image.open(io.BytesIO(member.read())) as image:
                        result = image_tensor(image.convert("RGBA"))
                    variants[variant].append(result)
                    variants[f"{variant}_clipped"].append(result * mask)

    truth = torch.stack(targets)[:, 3] >= 0.5
    support = torch.stack(masks)
    report = {"scope": "Provisional workflow targets; same inputs and frames as Aion job 16651873",
              "target_pixels_inside_feet_region": (truth & support).sum().item() / truth.sum().item(),
              "variants": {}}
    for name, tiles in variants.items():
        alpha = torch.stack(tiles)[:, 3] >= 0.5
        report["variants"][name] = {
            "pooled": fidelity(tiles, targets),
            "empty_frames": (~alpha.flatten(1).any(dim=1)).sum().item(),
            "pixels_outside_feet_region": (alpha & ~support).sum().item(),
            "samples": {},
        }
        for sample in sorted(set(sample_ids)):
            indices = [i for i, sid in enumerate(sample_ids) if sid == sample]
            report["variants"][name]["samples"][sample] = fidelity(
                [tiles[i] for i in indices], [targets[i] for i in indices])
    save_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "none", "feet", "predictions", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    measure(args.manifest, {"none": args.none, "feet": args.feet}, args.predictions, args.output)
