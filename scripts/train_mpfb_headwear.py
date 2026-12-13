"""Train a CPU head-anchor estimator and score reusable headwear translations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from equipment_fitter.data import rgba, save_json
from headwear_fit import crop_features, estimate_displacements, head_crop, model_instance, search_radius


DATA = Path("runs/mpfb-headwear-training")
OUTPUT = Path("runs/mpfb-headwear-fit")
ITEMS = ("helmet-cap", "helmet-flared")


def examples(rows, count, rng):
    inputs, targets = [], []
    for row in rows:
        image = rgba(DATA / row["folder"] / "base.png")
        head = np.array(row["head"])
        radius = search_radius(image.size)
        for offset in rng.uniform(-0.43, 0.43, size=(count, 2)) * radius:
            patch, origin, _ = head_crop(image, head + offset)
            features = crop_features(patch)
            target = (head - origin) / radius
            if rng.random() < 0.5:
                features = features[:, :, ::-1].copy()
                target[0] *= -1
            inputs.append(features)
            targets.append(target)
    return torch.from_numpy(np.stack(inputs)).float() / 255, torch.from_numpy(np.stack(targets)).float()


def paired_examples(rows, count, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["profile"], row["view"])].append(row)
    inputs, targets = [], []
    for frames in groups.values():
        images = [rgba(DATA / row["folder"] / "base.png") for row in frames]
        heads = np.array([row["head"] for row in frames])
        radius = search_radius(images[0].size)
        for _ in range(count):
            reference = rng.integers(len(frames))
            index = reference if rng.random() < 0.1 else rng.integers(len(frames))
            center = heads[reference] + rng.uniform(-0.15, 0.15, size=2) * radius
            features = np.concatenate([crop_features(head_crop(images[i], center)[0]) for i in (reference, index)])
            target = (heads[index] - heads[reference]) / radius
            if rng.random() < 0.5:
                features = features[:, :, ::-1].copy()
                target[0] *= -1
            inputs.append(features)
            targets.append(target)
    return torch.from_numpy(np.stack(inputs)).float() / 255, torch.from_numpy(np.stack(targets)).float()


def train(model, rows, steps, pairwise):
    rng = np.random.default_rng(6251)
    calibration = [row for row in rows if row["split"] == "calibration"]
    training = [row for row in rows if row["split"] == "train"]
    if pairwise:
        images, targets = paired_examples(training, 200, rng)
        validation, expected = paired_examples(calibration, 100, rng)
    else:
        images, targets = examples(training, 6, rng)
        validation, expected = examples(calibration, 4, rng)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    learned, best = None, float("inf")
    for step in range(1, steps + 1):
        indices = torch.randint(len(images), (48,))
        batch = images[indices]
        batch[:, ::2] *= torch.empty((len(indices), 1, 1, 1)).uniform_(0.75, 1.25)
        loss = F.smooth_l1_loss(model(batch), targets[indices], beta=0.075)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite head anchor loss at step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            with torch.inference_mode():
                predictions = model(validation)
                if pairwise:
                    identity = torch.cat((validation[:, :2], validation[:, :2]), dim=1)
                    predictions = predictions - model(identity)
                    weight = (predictions * expected).sum() / predictions.square().sum().clamp_min(1e-8)
                    motion_weight = weight.clamp(0, 1).item()
                else:
                    motion_weight = 1.0
                val = F.l1_loss(predictions * motion_weight, expected).item()
            if val < best:
                best = val
                learned = {"model": {name: value.detach().clone() for name, value in model.state_dict().items()},
                           "selected_step": step, "calibration_l1": val, "steps": steps,
                           "pairwise": pairwise, "motion_weight": motion_weight}
            print(f"step {step}: loss {loss.item():.4f}, calibration L1 {val:.4f}", flush=True)
    model.load_state_dict(learned["model"])
    return learned, {"training_crops": len(images), "calibration_crops": len(validation)}


def translated(sprite, displacement):
    output = Image.new("RGBA", sprite.size)
    output.paste(sprite, tuple(np.floor(displacement + 0.5).astype(int)))
    return output


def overlap(layer, target):
    a = np.asarray(layer.getchannel("A")) >= 128
    b = np.asarray(target.getchannel("A")) >= 128
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 1.0


def preview(folder, base, layers):
    size = 300
    image = Image.new("RGB", (size * len(layers), size + 22), "#eef2ed")
    draw = ImageDraw.Draw(image)
    for index, (title, layer) in enumerate(layers):
        tile = Image.alpha_composite(base, layer).resize((size, size), Image.Resampling.LANCZOS)
        image.paste(tile, (index * size, 22), tile)
        draw.text((index * size + 8, 4), title, fill="#233444")
    image.save(folder / "preview.png")


def evaluate(model, rows, *, pairwise, motion_weight):
    groups = defaultdict(list)
    for row in rows:
        if row["split"] == "test":
            groups[(row["profile"], row["view"])].append(row)
    scores = []
    for (profile, view), frames in groups.items():
        frames.sort(key=lambda row: row["index"])
        images = [rgba(DATA / row["folder"] / "base.png") for row in frames]
        first = frames[0]["head"]
        rigid, _ = estimate_displacements(images, 0, first)
        learned, _ = estimate_displacements(images, 0, first, model, pairwise=pairwise)
        truth = np.array([row["head"] for row in frames])
        offsets = {"static": np.zeros_like(truth), "silhouette": rigid, "learned": learned * motion_weight,
                   "unscaled_model": learned, "rig": truth - truth[0]}
        for item in ITEMS:
            ref = rgba(DATA / frames[0]["folder"] / f"{item}.png")
            for index, row in enumerate(frames[1:], 1):
                target = rgba(DATA / row["folder"] / f"{item}.png")
                predictions = {name: translated(ref, displacement[index]) for name, displacement in offsets.items()}
                scores.append({"profile": profile, "view": view, "index": index, "item": item, "scores": {
                    name: {"mask_iou": overlap(layer, target),
                           "anchor_error_pixels": float(np.linalg.norm(offsets[name][index] - offsets["rig"][index]))}
                    for name, layer in predictions.items()}})
                if index == 4 and view == "front" and item == "helmet-flared":
                    out = OUTPUT / profile
                    out.mkdir(exist_ok=True)
                    (out / "base.png").write_bytes((DATA / row["folder"] / "base.png").read_bytes())
                    predictions["learned"].save(out / "equipment.png")
                    target.save(out / "target.png")
                    preview(out, images[index], [("Silhouette", predictions["silhouette"]),
                                                 ("Learned head anchor", predictions["learned"]), ("Rendered target", target)])
    return scores


def averages(rows):
    first = rows[0]["scores"]
    return {name: {metric: mean(row["scores"][name][metric] for row in rows) for metric in first[name]}
            for name in first}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--absolute", action="store_true", help="Train the single-frame comparison model.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.manual_seed(6251)
    torch.set_num_threads(4)
    rows = json.loads((DATA / "labels.json").read_text())["frames"]
    pairwise = not args.absolute
    model = model_instance(4 if pairwise else 2)
    checkpoint, counts = train(model, rows, args.steps, pairwise)
    OUTPUT.mkdir(exist_ok=True)
    torch.save(checkpoint, OUTPUT / ("headwear.pt" if pairwise else "absolute-headwear.pt"))
    scores = evaluate(model.eval(), rows, pairwise=pairwise, motion_weight=checkpoint["motion_weight"])
    report = {
        "scope": "One marked reference head per body and facing. Predict translations on two held-out bodies at "
                 "four facings and score two separately rendered headwear designs with the same neutral reference. "
                 "Targets are unoccluded so the comparison isolates placement and projection.",
        **counts,
        "steps": checkpoint["steps"], "selected_step": checkpoint["selected_step"],
        "pairwise": pairwise, "motion_weight": checkpoint["motion_weight"],
        "means": averages(scores),
        "by_item": {item: averages([row for row in scores if row["item"] == item]) for item in ITEMS},
        "by_profile": {profile: averages([row for row in scores if row["profile"] == profile])
                       for profile in sorted({row["profile"] for row in scores})},
        "scores": scores,
    }
    save_json(OUTPUT / ("comparison.json" if pairwise else "absolute-comparison.json"), report)
    print(json.dumps(report["means"], indent=2), flush=True)


if __name__ == "__main__":
    main()
