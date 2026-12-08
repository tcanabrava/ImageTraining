"""Offline train/export/preview entry point for the first HPC job."""

import json
from pathlib import Path

from .data import load_dataset, require_development, save_json
from .inference import export_sample, infer
from .preview import preview_dataset
from .training import train


def run_pilot(manifest: Path, config: Path, output: Path, device: str) -> None:
    dataset = load_dataset(manifest)
    document, _ = dataset
    require_development(document)
    train(manifest, config, output, device, validated_dataset=dataset)
    settings = json.loads(config.read_text())
    threads = settings.get("threads", 4)
    prediction_manifest = {**document, "description": "Model predictions for the full animation layout.", "samples": []}
    for sample in document["samples"]:
        inputs = output / "inputs" / sample["id"]
        predictions = output / "predictions" / sample["id"]
        export_sample(manifest.parent, sample, document["frame_size"], inputs)
        if settings.get("architecture") == "canonical_transfer":
            (inputs / "reference-base.png").unlink(missing_ok=True)
            layout = json.loads((inputs / "layout.json").read_text())
            layout["source"] = ("Separately authored item centered at inference; see reference-provenance.json."
                                if "reference" in sample else "Frame-derived item centered at inference.")
            save_json(inputs / "layout.json", layout)
        infer(output / "last.pt", inputs / "base.png", inputs / "reference.png",
              inputs / "reference-base.png", inputs / "layout.json", predictions, device, threads)
        prediction_manifest["samples"].append({**{k: v for k, v in sample.items() if k != "reference"},
            "base": (inputs / "base.png").relative_to(output).as_posix(),
            "equipment": (predictions / "equipment.png").relative_to(output).as_posix()})
    path = output / "prediction-dataset.json"
    save_json(path, prediction_manifest)
    # An empty prediction is a valid failure to inspect, not invalid training data.
    preview_dataset(path, output / "previews", allow_empty=True)
    preview_dataset(manifest, output / "ground-truth-previews")
    if (manifest.parent / "CREDITS.csv").is_file():
        (output / "CREDITS.csv").write_bytes((manifest.parent / "CREDITS.csv").read_bytes())
    print(f"Pilot complete: {output / 'summary.json'}; compare previews/ with ground-truth-previews/", flush=True)
