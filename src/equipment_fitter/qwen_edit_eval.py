"""Score frozen and adapted Qwen on the exported development validation pairs."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from .data import asset_path, rgba, save_json
from .rgba_roundtrip import fidelity
from .tensors import image_tensor

VARIANTS = ("frozen", "lora")
SEED = 42
STEPS = 12


def validation_rows(dataset):
    provenance = json.loads((dataset / "provenance.json").read_text())
    rows = json.loads((dataset / "val.json").read_text())
    if (provenance["dataset"]["target_frames"]["test"] or not rows
            or any(not row["image"].startswith("val/") for row in rows)):
        raise ValueError("Expected development validation pairs")
    return provenance, rows


def prediction_path(output, variant, row):
    return output / variant / row["sample_id"] / f'{row["frame_index"]:04d}.png'


def generate(dataset, checkpoint, training_args, output, shard):
    from diffsynth.pipelines.qwen_image_21 import ModelConfig, QwenImage21Pipeline

    _, rows = validation_rows(dataset)
    samples = sorted({row["sample_id"] for row in rows})
    rows = [row for row in rows if row["sample_id"] == samples[shard]]
    args = json.loads(training_args.read_text())
    if args["lora_rank"] != 8:
        raise ValueError("Expected the rank-8 development adapter")
    pipe = QwenImage21Pipeline.from_pretrained(
        torch_dtype=torch.float32, device="cpu",
        model_configs=[ModelConfig(path=path) for path in json.loads(args["model_paths"])],
        processor_config=ModelConfig(path=args["processor_path"]),
    )
    pipe.eval()
    for variant in VARIANTS:
        if variant == "lora":
            pipe.load_lora(pipe.dit, str(checkpoint))
        for row in rows:
            path = prediction_path(output, variant, row)
            if path.exists():
                continue
            inputs = [rgba(asset_path(dataset, name)) for name in row["edit_image"]]
            result = pipe(prompt=row["prompt"], edit_image=inputs, width=256, height=256,
                          seed=SEED, num_inference_steps=STEPS)
            if result.mode != "RGBA" or result.size != (256, 256):
                raise ValueError("Qwen must return a 256×256 RGBA layer")
            path.parent.mkdir(parents=True, exist_ok=True)
            result.resize((64, 64), Image.Resampling.BOX).save(path)
            print(f"{variant} {row['sample_id']} frame {row['frame_index']}", flush=True)


def summarize(dataset, output):
    provenance, rows = validation_rows(dataset)
    targets = [image_tensor(rgba(asset_path(dataset, row["image"])).resize((64, 64), Image.Resampling.NEAREST))
               for row in rows]
    report = {"dataset": provenance["dataset"], "seed": SEED, "denoising_steps": STEPS, "variants": {}}
    for variant in VARIANTS:
        predictions = [image_tensor(rgba(prediction_path(output, variant, row))) for row in rows]
        samples = {}
        for sample in sorted({row["sample_id"] for row in rows}):
            indices = [i for i, row in enumerate(rows) if row["sample_id"] == sample]
            samples[sample] = fidelity([predictions[i] for i in indices], [targets[i] for i in indices])
        report["variants"][variant] = {"pooled": fidelity(predictions, targets), "samples": samples}
    save_json(output / "comparison.json", report)
    print(json.dumps({key: value["pooled"] for key, value in report["variants"].items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "output", "checkpoint", "training-args"):
        parser.add_argument("--" + name, type=Path, required=name in ("dataset", "output"))
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    if args.shard is None:
        summarize(args.dataset, args.output)
    else:
        generate(args.dataset, args.checkpoint.resolve(), args.training_args, args.output, args.shard)
