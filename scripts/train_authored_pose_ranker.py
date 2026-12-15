"""Learn to rank candidate rigid placements from authored equipment overlays."""

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from equipment_fitter.data import rgba, save_json
from equipment_fitter.rigid_motion import render_equipment_atlas, visible_pixels
from measure_lpc_tool_swing import fit_silhouette, tile
from measure_mpfb_equipment_variations import silhouette_iou
from prepare_mana_world_correspondences import CONFIG, DATASET


INPUT_SIZE = 80
OUTPUT = Path("runs/mana-world-authored-ranker")
HOLDOUT = Path("runs/mana-world-chop-transfer")
MARGINS = (0.0, 0.025, 0.05, 0.1, 0.2, 1.0)


def planes(image, grayscale=False):
    channels = [image.getchannel("A")]
    if grayscale:
        gray = np.asarray(image.convert("L"), dtype=np.uint16)
        alpha = np.asarray(channels[0], dtype=np.uint16)
        channels.insert(0, Image.fromarray((gray * alpha // 255).astype(np.uint8)))
    return np.stack([np.asarray(channel.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BOX))
                     for channel in channels])


def placed_candidates(reference, grip, poses):
    turned_images = {}
    for x, y, angle in poses:
        if angle not in turned_images:
            turned_images[angle] = reference.rotate(float(angle), Image.Resampling.NEAREST, center=grip)
        candidate = Image.new("RGBA", reference.size)
        candidate.paste(turned_images[angle], (round(x), round(y)))
        yield candidate


def model_inputs(clean, candidates):
    inputs = np.empty((len(candidates), 3, INPUT_SIZE, INPUT_SIZE), dtype=np.uint8)
    inputs[:, :2] = planes(clean, grayscale=True)
    for index, candidate in enumerate(candidates):
        inputs[index, 2:] = planes(candidate)
    return torch.from_numpy(inputs)


def target_ious(candidates, target):
    target_mask = visible_pixels(target)
    masks = (visible_pixels(candidate) for candidate in candidates)
    return [float(np.count_nonzero(mask & target_mask) / np.count_nonzero(mask | target_mask))
            for mask in masks]


def candidate_grid(manifest, prior):
    offsets, angles = manifest["candidate_offsets"], manifest["candidate_angles"]
    return np.array([prior, *(np.asarray(prior) + delta for delta in product(offsets, offsets, angles)
                              if delta != (0, 0, 0))], dtype=float)


def training_candidates(manifest, center, rng):
    count = manifest["training_candidates_per_frame"] - 2
    radii = np.array([5, 5, 24]) * rng.choice((0.6, 1, 2), size=(count, 1))
    perturbations = np.rint(rng.uniform(-1, 1, (count, 3)) * radii)
    return np.vstack(([0, 0, 0], center, np.asarray(center) + perturbations))


def corpus(dataset, manifest, supervision):
    data = json.loads((dataset / "dataset.json").read_text())
    size = data["canvas"]
    grip = tuple(manifest["training_reference_grip_px"])
    rng = np.random.default_rng(manifest["training_seed"])
    batches = {"train": [], "validation": []}
    donors = {}
    for case in data["clips"]:
        folder = dataset / case["folder"]
        base, reference, targets = (rgba(folder / f"{name}.png") for name in ("base", "reference", "target"))
        for index, info in enumerate(case["frames"]):
            clean, target = (tile(atlas, index, 0, size) for atlas in (base, targets))
            key = (case["action"], case["view"], info["phase"])
            if case["split"] == "train":
                fit = fit_silhouette([("stand", reference)], target, np.ones((size, size), dtype=bool), grip)
                donors.setdefault(key, fit["pose"])
                poses = training_candidates(manifest, fit["pose"], rng)
                if supervision == "rigid":
                    target = next(placed_candidates(reference, grip, [fit["pose"]]))
            else:
                poses = candidate_grid(manifest, donors[key])
            candidates = list(placed_candidates(reference, grip, poses))
            batches[case["split"]].append((model_inputs(clean, candidates),
                                           torch.tensor(target_ious(candidates, target), dtype=torch.float32)))
        if len(batches[case["split"]]) % 40 <= len(case["frames"]):
            print(f'Prepared {len(batches[case["split"]])} {case["split"]} correspondences', flush=True)
    return {name: (torch.cat([body for body, _ in entries]), torch.cat([iou for _, iou in entries]))
            for name, entries in batches.items()}


def model_instance():
    layers = []
    for first, last in ((3, 12), (12, 20), (20, 28), (28, 32)):
        layers.extend((nn.Conv2d(first, last, 3, stride=2, padding=1), nn.GroupNorm(4, last), nn.SiLU()))
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(32 * 25, 48), nn.SiLU(), nn.Linear(48, 1), nn.Sigmoid())


@torch.inference_mode()
def predict(model, inputs):
    return torch.cat([model(batch.float() / 255).flatten() for batch in inputs.split(96)])


def select(proposals, margin):
    best = proposals.argmax(dim=1, keepdim=True)
    difference = proposals.gather(1, best) - proposals[:, :1]
    return torch.where(difference > margin, best, 0)


def validate(model, inputs, labels, candidates):
    predicted = predict(model, inputs).reshape(-1, candidates)
    actual = labels.reshape(-1, candidates)
    return {margin: float(actual.gather(1, select(predicted, margin)).mean()) for margin in MARGINS}


def train(data, manifest, steps, threads):
    torch.manual_seed(manifest["training_seed"])
    torch.set_num_threads(threads)
    model = model_instance()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng = torch.Generator().manual_seed(manifest["training_seed"])
    inputs, labels = data["train"]
    candidates = len(candidate_grid(manifest, (0, 0, 0)))
    best_score, snapshot = -1.0, None
    trace = []
    for step in range(1, steps + 1):
        batch = torch.randint(len(inputs), (32,), generator=rng)
        prediction = model(inputs[batch].float() / 255).flatten()
        loss = F.smooth_l1_loss(prediction, labels[batch], beta=0.15)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            values = validate(model.eval(), *data["validation"], candidates)
            selected = max(reversed(MARGINS), key=values.get)
            trace.append({"step": step, "training_loss": float(loss.detach()), "validation_iou": values})
            if values[selected] > best_score:
                best_score = values[selected]
                snapshot = {"step": step, "margin": selected, "model": {k: v.detach().clone()
                                                                       for k, v in model.state_dict().items()}}
            model.train()
            print(f"{step}/{steps} validation IoU {values[selected]:.4f}, margin {selected:g}", flush=True)
    model.load_state_dict(snapshot["model"])
    snapshot["trace"] = trace
    return model.eval(), snapshot


def evaluate(model, manifest, margin, holdout, output):
    def choose(_case, clean, reference, grip, poses):
        candidates = list(placed_candidates(reference, grip, poses))
        predicted = predict(model, model_inputs(clean, candidates)).unsqueeze(0)
        return int(select(predicted, margin).item())

    return evaluate_placements(choose, manifest, holdout, output)


def evaluate_placements(choose, manifest, holdout, output):
    known = json.loads((holdout / "summary.json").read_text())
    results = {}
    for case, record in known["results"].items():
        folder = holdout / case
        base, reference = [rgba(folder / f"{name}.png") for name in ("base", "reference")]
        motion = json.loads((folder / "same_action-motion.json").read_text())
        size = motion["frame_size"][0]
        updated, used_grids = [], []
        grip = tuple(motion["source_grip_px"])
        for index, frame in enumerate(motion["frames"]):
            poses = candidate_grid(manifest, (*frame["offset_px"], frame["angle_degrees"]))
            clean = tile(base, index, 0, size)
            index_ranked = choose(case, clean, reference, grip, poses)
            x, y, angle = poses[index_ranked]
            updated.append({**frame, "offset_px": [float(x), float(y)], "angle_degrees": float(angle)})
            used_grids.append((poses, index_ranked))
        dest = output / case
        dest.mkdir(parents=True, exist_ok=True)
        edited = {**motion, "frames": updated}
        prediction = render_equipment_atlas(base, reference, edited)
        prediction.save(dest / "equipment.png")
        Image.alpha_composite(base, prediction).save(dest / "composite.png")
        save_json(dest / "motion.json", edited)
        target = rgba(folder / "target.png")
        rows = []
        for index, (poses, selected) in enumerate(used_grids):
            truth = tile(target, index, 0, size)
            labels = target_ious(placed_candidates(reference, grip, poses), truth)
            expected = record["visible_iou"]["same_action"][str(index)]
            actual = silhouette_iou(tile(prediction, index, 0, size), truth)
            if abs(labels[0] - expected) > 1e-8 or abs(labels[selected] - actual) > 1e-8:
                raise ValueError(f"{case} frame {index}: rendered scores disagree with the candidate grid")
            rows.append({"source_cel": record["target_cels"][index], "baseline_iou": expected,
                         "ranked_iou": actual, "candidate_search_iou": max(labels), "candidate_changed": selected != 0})
        results[case] = rows
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--supervision", choices=("authored", "rigid"), default="authored",
                        help="Use authored training silhouettes or the standing art rigidly aligned to them.")
    args = parser.parse_args()
    if min(args.steps, args.threads) < 1:
        parser.error("--steps and --threads must be positive")
    manifest = json.loads(args.config.read_text())
    data = corpus(args.dataset, manifest, args.supervision)
    model, report = train(data, manifest, args.steps, args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(report, args.output / "ranker.pt")
    results = evaluate(model, manifest, report["margin"], args.holdout, args.output)
    rows = [row for cases in results.values() for row in cases]
    summary = {"supervision": args.supervision, "means": {key: mean(row[key] for row in rows)
                         for key in ("baseline_iou", "ranked_iou", "candidate_search_iou")},
               "changed": sum(row["candidate_changed"] for row in rows), "scored_cels": len(rows),
               "training_candidates": len(data["train"][0]), "validation_candidates": len(data["validation"][0]),
               "selected_step": report["step"], "selection_margin": report["margin"],
               "validation_grid_oracle": float(data["validation"][1].reshape(
                   -1, len(candidate_grid(manifest, (0, 0, 0)))).amax(dim=1).mean()),
               "validation_trace": report["trace"], "results": results}
    save_json(args.output / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("means", "changed", "scored_cels")}, indent=2))


if __name__ == "__main__":
    main()
