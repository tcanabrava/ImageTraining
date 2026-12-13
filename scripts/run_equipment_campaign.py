"""Dispatch equipment training experiments and score their checkpoints on the fixed tests."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import mean, stdev
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from measure_lpc_equipment_fitting import probe as lpc_probe
from mpfb_equipment_learning import MASK_SIZE, PlacementModel, build_visibility_model
from train_mpfb_equipment_fitting import evaluate as evaluate_full_fit
from train_mpfb_weapon_guides import BASELINE, TEST_ROOT, TRAIN_ROOT, evaluate as evaluate_weapons


CONFIG = Path("configs/equipment-campaign.json")
PACK = Path("data/equipment-campaign/visibility.npz")
ARTIFACTS = Path("runs/equipment-campaign")


def load_config(path):
    config = json.loads(path.read_text())
    ids = [row["id"] for row in config["jobs"]]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"[a-z0-9-]+", item) for item in ids):
        raise ValueError("Campaign tasks need unique, safe identifiers.")
    if any(row["task"] not in ("weapon", "visibility") for row in config["jobs"]):
        raise ValueError("Unknown campaign task.")
    return config


def verify_inputs(args, config):
    profiles = sorted(args.training.glob("*/frames.json"))
    if not profiles:
        raise ValueError(f"No rendered cohorts in {args.training}.")
    bodies = set()
    counts = {"train": 0, "validation": 0}
    for path in profiles:
        for row in json.loads(path.read_text())["frames"]:
            if row["category"] not in ("sword", "axe"):
                continue
            bodies.add((args.training / row["folder"]).parent / "base.png")
            if not row["reference"]:
                counts[row["split"]] += 1
    missing = [path for path in sorted(bodies) if not path.is_file()]
    if missing or not counts["train"] or not counts["validation"]:
        raise ValueError(f"Weapon inputs incomplete. Missing reads include {missing[:3]}.")
    with np.load(args.pack) as packed:
        masks = {}
        for split in counts:
            mask_planes = packed[f"{split}_planes"]
            kinds = packed[f"{split}_categories"]
            if mask_planes.shape[1:] != (4, MASK_SIZE, MASK_SIZE) or not len(kinds) or len(mask_planes) != len(kinds):
                raise ValueError(f"Invalid visibility inputs for {split}.")
            masks[split] = len(mask_planes)
    print(json.dumps({"jobs": len(config["jobs"]), "body_images": len(bodies), "weapon_examples": counts,
                      "visibility_examples": masks}, indent=2))


def run_job(args, config):
    jobs = config["jobs"]
    if not 0 <= args.index < len(jobs):
        raise ValueError(f"Array index must be between 0 and {len(jobs) - 1}.")
    row = jobs[args.index]
    output = args.artifacts / row["id"]
    if (output / "training.json").exists():
        raise ValueError(f"Training output already exists in {output}.")
    options = ["--device", args.device, "--threads", str(args.threads), "--output", str(output)]
    if row["task"] == "weapon":
        entry = "train_mpfb_weapon_guides.py"
        mix = config["pixel_mix"] if row.get("pixelized") else 0
        options += ["--training", str(args.training), "--steps", str(args.steps or config["weapon_steps"]),
                    "--seed", str(row["seed"]), "--sampling", row["sampling"], "--pixel-mix", str(mix)]
        if row.get("handed"):
            options.append("--handed")
        if row.get("identity_mix"):
            options += ["--identity-mix", str(row["identity_mix"])]
    else:
        entry = "train_equipment_campaign_visibility.py"
        options += ["--pack", str(args.pack), "--steps", str(args.steps or config["visibility_steps"])]
        if row.get("isolated_only"):
            options.append("--isolated-only")
    output.mkdir(parents=True, exist_ok=True)
    runtime = {"job": row, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "array_index": args.index, "arguments": options}
    (output / "run.json").write_text(json.dumps(runtime, indent=2) + "\n")
    subprocess.run([sys.executable, "-u", str(Path(__file__).with_name(entry)), *options], check=True)


def average_seeds(reports):
    families = {}
    for row in reports.values():
        if row.get("task") != "weapon":
            continue
        families.setdefault(row["condition"], []).append(row)
    means = {}
    for name, group in families.items():
        summary = {"seeds": sorted(row["seed"] for row in group)}
        for category in ("sword", "axe"):
            values = [row["blender"][category]["two_guides"] for row in group if category in row["blender"]]
            if values:
                summary[category] = {"mean_iou": round(mean(values), 6),
                                     "sd": round(stdev(values), 6) if len(values) > 1 else None}
        means[name] = summary
    return means


def evaluate(args, config):
    device = torch.device("cpu")
    baseline = torch.load(args.baseline, map_location=device, weights_only=True)
    args.output.mkdir(parents=True, exist_ok=True)
    existing_lpc = lpc_probe(args.lpc, args.output / "baseline-lpc", baseline)
    results, missing = {}, []
    prior = config.get("prior_weapon_run")
    jobs = ([{**prior, "task": "weapon"}] if prior else []) + config["jobs"]
    for job in jobs:
        name, task = job["id"], job["task"]
        checkpoint = (args.prior if prior and name == prior["id"] else
                      args.artifacts / name / ("weapon-guides.pt" if task == "weapon" else "visibility.pt"))
        if not checkpoint or not checkpoint.is_file():
            missing.append(name)
            continue
        weights = torch.load(checkpoint, map_location=device, weights_only=True)
        destination = args.output / name
        destination.mkdir(parents=True, exist_ok=True)
        scoring = SimpleNamespace(holdout=args.holdout, output=destination, device="cpu",
                                  checkpoint=checkpoint, baseline=args.baseline, limit=args.limit)
        if task == "weapon":
            evaluate_weapons(scoring)
            comparison = json.loads((destination / "comparison.json").read_text())
            lpc = lpc_probe(args.lpc, destination / "lpc", baseline, weights)
            if job.get("handed"):
                condition = "handed-identity" if job.get("identity_mix") else "handed"
                mirrored = SimpleNamespace(holdout=args.holdout, output=destination / "mirrored", device="cpu",
                                           checkpoint=checkpoint, baseline=args.baseline, limit=args.limit,
                                           mirror_holdout=True)
                mirrored.output.mkdir(parents=True, exist_ok=True)
                evaluate_weapons(mirrored)
                left_comparison = json.loads((mirrored.output / "comparison.json").read_text())
            else:
                condition = "pixel-mix" if job.get("pixelized") else job["sampling"]
            results[name] = {"task": task, "condition": condition, "seed": job["seed"],
                             "checkpoint": str(checkpoint), "training": comparison["training"],
                             "blender": comparison["by_category"], "lpc_axe": lpc["axe"]}
            if job.get("handed"):
                results[name]["blender_mirrored"] = left_comparison["by_category"]
        else:
            visibility, placement = build_visibility_model(), PlacementModel()
            visibility.load_state_dict(weights["visibility"])
            placement.load_state_dict(baseline["placement"])
            placement.eval()
            visibility.eval()
            fitted = evaluate_full_fit(scoring, device, placement, visibility, weights["report"]["thresholds"])
            review = {**baseline, "visibility": weights["visibility"],
                      "report": {**baseline["report"], "visibility": weights["report"]}}
            lpc = lpc_probe(args.lpc, destination / "lpc", review)
            results[name] = {"task": task, "checkpoint": str(checkpoint), "training": weights["report"],
                             "blender": fitted, "lpc": lpc}
    report = {"missing": missing, "weapon_means": average_seeds(results), "lpc_baseline": existing_lpc,
              "runs": results}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"missing": missing, "weapon_means": report["weapon_means"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check all input artifacts before submitting.")
    mode.add_argument("--index", type=int, help="Run one training task from the campaign.")
    mode.add_argument("--evaluate", action="store_true", help="Score checkpoints that have been collected.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--training", type=Path, default=TRAIN_ROOT)
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--holdout", type=Path, default=TEST_ROOT)
    parser.add_argument("--lpc", type=Path, default=Path("data/lpc-equipment-placement-holdout"))
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "evaluation")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--prior", type=Path, help="Checkpoint from the already submitted uniform seed-42 job.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, help="Override the job step count for a smoke run.")
    parser.add_argument("--limit", type=int, help="Limit the Blender scoring cases for a smoke run.")
    args = parser.parse_args()
    if args.threads < 1 or (args.steps is not None and args.steps < 1):
        parser.error("Threads and steps must be positive.")
    torch.set_num_threads(args.threads)
    config = load_config(args.config)
    if args.check:
        verify_inputs(args, config)
    elif args.evaluate:
        evaluate(args, config)
    else:
        run_job(args, config)


if __name__ == "__main__":
    main()
