"""Run one Qwen-Image-2.1 LoRA update against the exported train split."""

import argparse
import csv
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

from .data import asset_path, save_json

DIFFSYNTH_REVISION = "040ba98b3769726bb0df9f6ad253b901b9362af8"


def prepare(dataset, output):
    provenance = json.loads((dataset / "provenance.json").read_text())
    if provenance["dataset"]["target_frames"]["test"]:
        raise ValueError("Reserved test targets must not enter the LoRA experiment")
    if provenance["working_size"] != [256, 256]:
        raise ValueError("The Qwen LoRA smoke experiment expects 256×256 examples")
    train = json.loads((dataset / "train.json").read_text())
    if not train:
        raise ValueError("No training examples")
    example = train[0]
    train_dir = dataset.resolve() / "train"
    if any(not asset_path(dataset, path).is_relative_to(train_dir)
           for path in (example["image"], *example["edit_image"])):
        raise ValueError("The smoke example must come from the training split")
    output.mkdir(parents=True)
    metadata = output / "smoke-train.json"
    save_json(metadata, [example])
    return metadata


def run(dataset, model, trainer, output, *, device="cuda", cpu_offload=False):
    import torch

    if device == "cuda" and (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8):
        raise RuntimeError("The pinned BF16 trainer requires a CUDA GPU with compute capability 8.0 or newer")
    if device == "cpu" and cpu_offload:
        raise ValueError("CPU offload is for CUDA runs")
    from safetensors.torch import load_file

    revision = subprocess.check_output(["git", "-C", trainer, "rev-parse", "HEAD"], text=True).strip()
    if revision != DIFFSYNTH_REVISION:
        raise ValueError(f"Use DiffSynth-Studio revision {DIFFSYNTH_REVISION}")
    model_paths = []
    for folder, pattern, count in (
        ("transformer", "diffusion_pytorch_model-*.safetensors", 2),
        ("text_encoder", "model-*.safetensors", 4),
    ):
        shards = sorted(str(path) for path in (model / folder).glob(pattern))
        if len(shards) != count:
            raise ValueError(f"Expected {count} local {folder} shards, found {len(shards)}")
        model_paths.append(shards)
    vae = model / "vae/diffusion_pytorch_model.safetensors"
    processor = model / "processor"
    if not vae.is_file() or not (processor / "preprocessor_config.json").is_file():
        raise ValueError("The local Qwen image model needs its VAE weights and processor files")
    model_paths.append(str(vae))

    metadata = prepare(dataset, output)
    trainer_script = trainer / "examples/qwen_image_21/model_training/train.py"
    if device == "cpu":
        source = trainer_script.read_text()
        marker = "torch_dtype=torch.bfloat16, device=device"
        if source.count(marker) != 1:
            raise ValueError("Could not identify the precision setting in the pinned trainer")
        # Keep the original checkout intact and retain the exact FP32 script with the run.
        trainer_script = output / "train-fp32.py"
        trainer_script.write_text(source.replace(marker, "torch_dtype=torch.float32, device=device"))
    command = [
        sys.executable, str(trainer_script),
        "--dataset_base_path", str(dataset), "--dataset_metadata_path", str(metadata),
        "--data_file_keys", "image,edit_image", "--extra_inputs", "edit_image",
        "--width", "256", "--height", "256", "--model_paths", json.dumps(model_paths),
        "--processor_path", str(processor), "--lora_base_model", "dit",
        "--lora_target_modules", "", "--lora_rank", "8",
        "--use_gradient_checkpointing", "--num_epochs", "1", "--learning_rate", "1e-4",
        "--warm_up_steps", "0", "--save_steps", "1", "--enable_csv_log",
        "--remove_prefix_in_ckpt", "pipe.dit.", "--output_path", str(output),
    ]
    if cpu_offload:
        command.append("--enable_model_cpu_offload")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "DIFFSYNTH_SKIP_DOWNLOAD": "True",
           "PYTHONPATH": str(trainer) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    if device == "cpu":
        env["ACCELERATE_USE_CPU"] = "true"
    started = time.perf_counter()
    subprocess.run(command, env=env, check=True)
    training_process_seconds = time.perf_counter() - started
    with (output / "loss.csv").open(newline="") as file:
        losses = [float(row["value"]) for row in csv.DictReader(file) if row["key"] == "loss"]
    if len(losses) != 1 or not math.isfinite(losses[0]):
        raise ValueError(f"Expected one finite training loss, got {losses}")
    checkpoint = output / "step-1.safetensors"
    state = load_file(checkpoint)
    if (not state or any("lora_" not in key for key in state)
            or any(not tensor.isfinite().all() for tensor in state.values())
            or not any(torch.count_nonzero(tensor) for key, tensor in state.items() if "lora_B" in key)):
        raise ValueError("The checkpoint must contain finite, updated LoRA weights")
    save_json(output / "smoke.json", {
        "diffsynth_revision": revision, "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else None,
        "dtype": "float32" if device == "cpu" else "bfloat16", "loss": losses[0],
        "training_process_seconds": training_process_seconds,
        "training_process_peak_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "adapter": checkpoint.name, "rank": 8, "cpu_offload": cpu_offload, "tensors": len(state),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "model", "trainer", "output"):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cpu-offload", action="store_true")
    args = parser.parse_args()
    run(args.dataset, args.model, args.trainer, args.output, device=args.device, cpu_offload=args.cpu_offload)
