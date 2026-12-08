"""Measure Qwen-Image-2.1 codec fidelity on fitted RGBA layers before adaptation."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .appearance import exported, metrics
from .data import asset_path, frame, load_dataset, require_development, rgba, save_json, scored_indices
from .preview import checkerboard
from .tensors import image_tensor
from .training import environment, select_device

SCALES = (1, 2, 4)
GATE = {"alpha_iou_min": 0.95, "boundary_f1_min": 0.90, "foreground_composite_mae_max": 12 / 255}


def inner_boundary(mask):
    padded = F.pad((~mask).float(), (1, 1, 1, 1), value=1)
    return mask & (F.max_pool2d(padded, kernel_size=3, stride=1) > 0)


def fidelity(predictions, targets):
    prediction = torch.stack(predictions)
    target = torch.stack(targets)
    binary_prediction = [exported(img) for img in prediction]
    binary_target = [exported(img) for img in target]
    result = metrics(binary_prediction, binary_target)
    pred_edge = inner_boundary(prediction[:, 3:4] >= 0.5)
    target_edge = inner_boundary(target[:, 3:4] >= 0.5)
    edge_total = pred_edge.sum().item() + target_edge.sum().item()
    result["boundary_f1"] = 2 * (pred_edge & target_edge).sum().item() / edge_total if edge_total else 1.0
    result["soft_alpha_mae"] = (prediction[:, 3] - target[:, 3]).abs().mean().item()
    alpha = target[:, 3:4]
    color_error = (prediction[:, :3] * prediction[:, 3:4] - target[:, :3] * alpha).abs()
    foreground_error = (color_error * alpha).sum().item() / max(3 * alpha.sum().item(), 1)
    result["soft_target_foreground_composite_mae"] = foreground_error
    return result


def select_tiles(manifest, document):
    size = document["frame_size"]
    for sample in document["samples"]:
        if sample["split"] != "val":
            continue
        path = asset_path(manifest.parent, sample["equipment"])
        sheet = rgba(path)
        candidates = [
            (i, frame(sheet, sample, i, size)) for i in scored_indices(sheet, sample, size)
        ]
        visible = [(i, tile) for i, tile in candidates if tile.getchannel("A").getbbox()]
        if visible:
            yield sample, visible if len(visible) <= 2 else [visible[0], visible[-1]]


@torch.inference_mode()
def reconstruct(codec, tile, scale, device, dtype):
    width, height = tile.size
    full_size = (width * scale, height * scale)
    pixels = tile.resize(full_size, Image.Resampling.NEAREST)
    tensor = image_tensor(pixels)
    tensor[:3].masked_fill_(tensor[3:4] == 0, 0)
    tensor = tensor[None, :, None].to(device=device, dtype=dtype) * 2 - 1
    latent = codec.encode(tensor).latent_dist.mode()
    decoded = codec.decode(latent).sample
    if decoded.shape != tensor.shape or not torch.isfinite(decoded).all():
        raise ValueError(f"Invalid RGBA codec output: {list(decoded.shape)}")
    rgba_pixels = ((decoded[0, :, 0].float().cpu() + 1) / 2).clamp(0, 1)
    image = Image.fromarray((rgba_pixels.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    return image.resize(tile.size, Image.Resampling.BOX), list(latent.shape[1:])


def run(manifest, vae, output, requested_device="cpu", threads=4):
    document, dataset = load_dataset(manifest)
    require_development(document)
    selected = list(select_tiles(manifest, document))
    if not selected:
        raise ValueError("No visible validation tiles")
    if any(n % 16 for n in document["frame_size"]):
        raise ValueError("Qwen's codec requires frame dimensions divisible by 16")
    if output.exists():
        raise ValueError("Choose a new output directory")
    if threads < 1:
        raise ValueError("threads must be positive")

    from diffusers import AutoencoderKLQwenImage21, __version__

    torch.set_num_threads(threads)
    device = select_device(requested_device)
    # FP32 provides a reference run on CPU and also works on older CUDA GPUs.
    dtype = torch.float32
    codec, loading = AutoencoderKLQwenImage21.from_pretrained(
        str(vae), local_files_only=True, use_safetensors=True, torch_dtype=dtype, output_loading_info=True
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"VAE checkpoint does not match the RGBA codec: {loading}")
    codec.eval().requires_grad_(False).to(device)
    width, height = document["frame_size"]
    report = {
        "environment": environment(device), "diffusers": __version__, "dtype": str(dtype), "dataset": dataset,
        "source": "Qwen-Image-2.1 standalone RGBA VAE",
        "selection": "First and last nonempty eligible target per validation sample",
        "preview_columns": ["original", *[f"{scale}x" for scale in SCALES]],
        "gate": GATE, "scales": {},
    }
    for name in ("config.json", "diffusion_pytorch_model.safetensors"):
        with (vae / name).open("rb") as file:
            report[name + "_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()

    output.mkdir(parents=True)
    targets = [image_tensor(tile) for _, tiles in selected for _, tile in tiles]
    pooled = {scale: [] for scale in SCALES}
    sizes = {}
    per_sample = {scale: {} for scale in SCALES}
    board = checkerboard((width, height))
    started = time.perf_counter()
    for sample, tiles in selected:
        sheet = Image.new("RGB", (width * (1 + len(SCALES)), height * len(tiles)))
        truth = [image_tensor(tile) for _, tile in tiles]
        for row, (_, tile) in enumerate(tiles):
            sheet.paste(Image.alpha_composite(board, tile).convert("RGB"), (0, row * height))
        for column, scale in enumerate(SCALES, 1):
            predictions = []
            for row, (_, tile) in enumerate(tiles):
                reconstructed, sizes[scale] = reconstruct(codec, tile, scale, device, dtype)
                predictions.append(image_tensor(reconstructed))
                sheet.paste(Image.alpha_composite(board, reconstructed).convert("RGB"), (column * width, row * height))
            pooled[scale].extend(predictions)
            per_sample[scale][sample["id"]] = {
                "design_id": sample["design_id"], "frame_indices": [i for i, _ in tiles],
                **fidelity(predictions, truth),
            }
        sheet.resize((sheet.width * 4, sheet.height * 4), Image.Resampling.NEAREST).save(output / f"{sample['id']}.png")
        print(f"Reconstructed {sample['id']}", flush=True)

    for scale, predictions in pooled.items():
        summary = fidelity(predictions, targets)
        report["scales"][str(scale)] = {
            "resolution": [width * scale, height * scale], "latent_shape": sizes[scale],
            "metrics": summary, "samples": per_sample[scale],
            "passes": (summary["alpha_iou"] >= GATE["alpha_iou_min"]
                       and summary["boundary_f1"] >= GATE["boundary_f1_min"]
                       and summary["target_foreground_composite_mae"] <= GATE["foreground_composite_mae_max"]),
        }
    report["elapsed_seconds"] = time.perf_counter() - started
    save_json(output / "roundtrip.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "vae", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.manifest, args.vae, args.output, args.device, args.threads)
