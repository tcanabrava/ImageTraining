"""Test foot-centered conditioning with an existing Qwen LoRA."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from .canonical import attachment_mask
from .data import asset_path, rgba, save_json
from .qwen_edit_data import PROMPT as ORIGINAL_PROMPT
from .qwen_edit_eval import SEED, STEPS, prediction_path, validation_rows
from .rgba_roundtrip import fidelity
from .tensors import image_tensor

CROP = 40
FRAME = (64, 64)
WORKING = (256, 256)
PROMPT = (
    "Fit the equipment from the second image exactly onto the feet of the character in the first image. "
    "The first image is a lower-body crop. Leave every other pixel transparent, including the character's legs "
    "above the equipment. Return only the fitted footwear in its exact position in the first image."
)


def foot_crop(body):
    """Return a fixed square focused on the lower body using only the pose."""
    mask = attachment_mask(image_tensor(body), "feet")[0]
    ys, xs = torch.where(mask > 0)
    left = max(0, min(body.width - CROP, (xs.min().item() + xs.max().item() + 1 - CROP) // 2))
    bottom = min(body.height, max(CROP, ys.max().item() + 2))
    return left, bottom - CROP, left + CROP, bottom


@torch.inference_mode()
def run(dataset, checkpoint, training_args, existing, output, sample, variant="crop-and-prompt", seed=SEED):
    from diffsynth.pipelines.qwen_image_21 import ModelConfig, QwenImage21Pipeline

    _, rows = validation_rows(dataset)
    rows = [row for row in rows if row["sample_id"] == sample]
    if not rows:
        raise ValueError(f"No development frames for {sample}")
    output.mkdir(parents=True, exist_ok=False)
    args = json.loads(training_args.read_text())
    pipe = QwenImage21Pipeline.from_pretrained(
        torch_dtype=torch.float32, device="cpu",
        model_configs=[ModelConfig(path=path) for path in json.loads(args["model_paths"])],
        processor_config=ModelConfig(path=args["processor_path"]),
    ).eval()
    pipe.load_lora(pipe.dit, str(checkpoint.resolve()))

    targets, original, clipped, generated = [], [], [], []
    crops = {}
    for row in rows:
        body_path, icon_path = row["edit_image"]
        body = rgba(asset_path(dataset, body_path)).resize(FRAME, Image.Resampling.NEAREST)
        icon = rgba(asset_path(dataset, icon_path))
        box = (0, 0, *FRAME) if variant in ("prompt-only", "full-body") else foot_crop(body)
        crop = body.crop(box).resize(WORKING, Image.Resampling.NEAREST)
        prompt = PROMPT
        if variant in ("crop-only", "full-body"):
            prompt = ORIGINAL_PROMPT
        elif variant == "prompt-only":
            prompt = PROMPT.replace("The first image is a lower-body crop. ", "")
        generated_crop = pipe(prompt=prompt, edit_image=[crop, icon], width=WORKING[0], height=WORKING[1],
                              seed=seed, num_inference_steps=STEPS)
        if generated_crop.mode != "RGBA" or generated_crop.size != WORKING:
            raise ValueError("Expected 256×256 RGBA output")
        canvas = Image.new("RGBA", FRAME)
        canvas.paste(generated_crop.resize((box[2] - box[0], box[3] - box[1]), Image.Resampling.BOX), box[:2])
        index = row["frame_index"]
        canvas.save(output / f"{index:04d}.png")
        crops[str(index)] = box
        generated.append(image_tensor(canvas))
        target = rgba(asset_path(dataset, row["image"])).resize(FRAME, Image.Resampling.NEAREST)
        targets.append(image_tensor(target))
        previous = image_tensor(rgba(prediction_path(existing, "lora", row)))
        original.append(previous)
        clipped.append(previous * attachment_mask(image_tensor(body), "feet"))
        print(f"{sample} frame {index} complete", flush=True)

    scores = {}
    for name, predictions in (("lora", original), ("lora_clipped", clipped), (variant, generated)):
        scores[name] = {**fidelity(predictions, targets),
                           "empty_frames": sum(not (tile[3] >= .5).any().item() for tile in predictions)}
    report = {"scope": "Diagnostic on a known failure slice with unreviewed targets",
              "variant": variant, "prompt": prompt,
              "sample": sample, "seed": seed, "existing_prediction_seed": SEED,
              "denoising_steps": STEPS, "crop_boxes": crops, "scores": scores}
    save_json(output / "comparison.json", report)
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "training-args", "existing", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--variant", choices=("crop-and-prompt", "crop-only", "prompt-only", "full-body"),
                        default="crop-and-prompt")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run(args.dataset, args.checkpoint, args.training_args, args.existing, args.output, args.sample, args.variant, args.seed)
