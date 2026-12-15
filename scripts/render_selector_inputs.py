"""Render target-free, aligned candidate and body crops for the placement selector."""

import argparse
from hashlib import sha256
from multiprocessing import get_context

import numpy as np
from PIL import Image
import torch

from crossfit_attachments import CONFIG, OUTPUT
from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from mpfb_equipment_learning import image_channels
from train_joint_grip import CONFIG as JOINT, cohort, read


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bank_for(split):
    source = "train" if split == "held" else split
    path = banks.OUTPUT / f"{source}-bank.json"
    bank = read(path)
    if bank["protocol"] != read(banks.PROTOCOL):
        raise ValueError("Placement protocol mismatch")
    root, size, scale, pairs = cohort(source, read(JOINT))
    by_key = {r["folder"]: (r, ref) for r, ref in pairs}
    rows = bank["rows"]
    if split == "held":
        groups = read(CONFIG)["held_bodies"]
        bank["hashes"] = {}
        for seed in bank["protocol"]["seeds"]:
            all_poses = {}
            for fold, bodies in enumerate(groups):
                folder = OUTPUT / f"fold-{fold}-{seed}"
                log = read(folder / "training.json")
                poses = read(folder / "predictions.json")
                bank["hashes"][f"{fold}-{seed}"] = {
                    name: digest(folder / name) for name in ("training.json", "native.pt", "predictions.json")
                }
                if (
                    log["seed"] != seed
                    or log["held"] != bodies
                    or set(log["train"]) != set(groups[1 - fold])
                    or len(poses) != log["held_rows"]
                    or set(log["train"]) & set(bodies)
                    or any(by_key[k][0]["body"] not in bodies for k in poses)
                ):
                    raise ValueError("Held predictions overlap training profiles")
                all_poses.update(poses)
            if set(all_poses) != {r["folder"] for r in rows}:
                raise ValueError("Incomplete held cohort")
            for r in rows:
                r["seeds"][str(seed)] = all_poses[r["folder"]]
        path = OUTPUT / "held-bank.json"
        save_json(path, bank)
    cfg = read(CONFIG)
    return path, [(root, size, scale, *by_key[r["folder"]], r, cfg, split == "held") for r in rows]


def window(center, size, fraction):
    side = round(size * fraction)
    x, y = [round(c - side / 2) for c in center]
    return (x, y, x + side, y + side)


@torch.inference_mode()
def render(task):
    root, size, scale, row, ref, record, cfg, score = task
    body = banks.cached(banks.base_path(root, row))
    art = banks.cached(root / ref["folder"] / "unoccluded.png")
    (prior,) = banks.target_guides(banks.placement, root, row, ref, size, scale, banks.CPU)
    cat = row["category"]
    if score:
        target = banks.visible_target(
            banks.image(root / row["folder"] / "unoccluded.png"),
            banks.image(root / row["folder"] / "matte.png"),
        )
    images = []
    scores = {}
    for seed, poses in record["seeds"].items():
        box = window(poses[1][:2], size, cfg["patch_fraction"])

        def crop(layer):
            return layer.crop(box).resize((cfg["patch_side"],) * 2, Image.Resampling.BILINEAR)

        channels = list(image_channels(crop(body)))
        scores[seed] = []
        for p in poses:
            layer = banks.affine_fit(art, ref["parts"][0], banks.guide_for(prior, p))
            visible = banks.apply_visibility(
                banks.visibility, body, layer, cat, banks.CPU, banks.thresholds[cat]["threshold"]
            )
            channels.append(np.asarray(crop(visible.getchannel("A"))))
            if score:
                scores[seed].append(banks.silhouette_iou(visible, target))
        images.append(np.stack(channels))
    return np.stack(images), scores


def build(split, workers):
    path, tasks = bank_for(split)
    print(split, len(tasks), flush=True)
    inputs, targets = [], []
    with get_context("spawn").Pool(workers, initializer=banks.initialize) as pool:
        for i, (images, scores) in enumerate(pool.imap(render, tasks, chunksize=6), 1):
            inputs.append(images)
            targets.append(scores)
            if i % 96 == 0:
                print(split, i, flush=True)
    bank_hash = digest(path)
    if split == "held":
        save_json(OUTPUT / "held-scores.json", dict(bank_sha256=bank_hash, scores=targets))
    tensor = torch.from_numpy(np.stack(inputs)).transpose(0, 1).contiguous().flatten(0, 1)
    torch.save(dict(images=tensor, bank_sha256=bank_hash, config=read(CONFIG)), OUTPUT / f"{split}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=("train", "validation", "test", "held"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        build(split, args.workers)
