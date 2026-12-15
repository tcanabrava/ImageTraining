"""Generate frozen three-pose banks and label them with rendered visible IoU."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_attachment_shortlists import guide_for
from measure_mpfb_equipment_variations import affine_fit, silhouette_iou, visible_target
from mpfb_equipment_learning import PlacementModel, apply_visibility, build_visibility_model
from train_joint_grip import CONFIG, OUTPUT as JOINT, JointGrip, cohort, extract, load_parent, read
from train_mpfb_equipment_fitting import base_path, image, target_guides
from train_mpfb_weapon_guides import BASELINE

PROTOCOL = Path("configs/blender-orientation.json")
OUTPUT = Path("runs/blender-orientation")
CPU = torch.device("cpu")
BANKS = {"location": (1, 0, 2), "orientation": (1, 3, 4)}


def training_indices(pairs, stride):
    result = []
    for i, (r, _) in enumerate(pairs):
        if r["clip"] == "geometry":
            continue
        phase = int(r["pose"].split("-")[-1])
        offset = sum(int(r[key].split("-")[-1]) for key in ("body", "view", "clip"))
        if (phase - offset) % stride == 0:
            result.append(i)
    return result


def candidates(pose, angle):
    """Reuse the central pose across both banks. Positive angle rotates clockwise in image space."""
    radians = np.deg2rad(angle)
    c, s = np.cos(radians), np.sin(radians)
    x, y, u, v = pose[1]
    return [
        *pose,
        [x, y, float(c * u - s * v), float(s * u + c * v)],
        [x, y, float(c * u + s * v), float(c * v - s * u)],
    ]


def packed_features(pack, points):
    # All inputs are derived from the clean image, source markers and frozen predictions.
    shared = pack["features"][:, 1]
    delta = points - points[:, 1:2]
    return torch.cat([shared, points.flatten(1), delta.flatten(1) * 10], dim=1)


@torch.no_grad()
def prepare(split, protocol):
    torch.set_num_threads(4 if split == "train" else 3)
    settings = read(CONFIG)
    root, size, scale, pairs = cohort(split, settings)
    indices = (
        training_indices(pairs, protocol["training_phase_stride"])
        if split == "train"
        else list(range(len(pairs)))
    )
    selected = [pairs[i] for i in indices]
    rows = [dict(folder=r["folder"], category=r["category"], pose=r["pose"], seeds={}) for r, _ in selected]
    fingerprints = {}
    for seed in protocol["seeds"]:
        parent, digest = load_parent(seed)
        folder = JOINT / f"seed-{seed}"
        if split == "train":
            # Keep original batch boundaries, even when only some rows have labels.
            full = extract(parent, (root, size, scale, pairs), settings)
            pack = {k: v[indices] for k, v in full.items()}
            del full
        else:
            pack = extract(parent, (root, size, scale, selected), settings)
        path = folder / "native.pt"
        state = torch.load(path, map_location=CPU, weights_only=True)
        if (
            state["parent_sha256"] != digest
            or state["settings"] != settings
            or state["seed"] != seed
            or state["mode"] != "native"
        ):
            raise ValueError("Unexpected joint checkpoint")
        model = JointGrip(state["width"]).eval()
        model.load_state_dict(state["model"])
        outputs = []
        batch = 48 if split == "train" else len(selected)
        for i in range(0, len(selected), batch):
            inputs = [pack[k][i : i + batch] for k in ("features", "native", "centers", "parent")]
            outputs.append(model(*inputs)[0])
        points = torch.cat(outputs)
        features = packed_features(pack, points)
        feature_file = OUTPUT / f"{split}-{seed}.pt"
        torch.save(features, feature_file)
        fingerprints[seed] = {
            "joint": sha256(path.read_bytes()).hexdigest(),
            "features": sha256(feature_file.read_bytes()).hexdigest(),
        }
        previous = read(JOINT / f"{split}-predictions.json")[str(seed)] if split != "train" else None
        for row, p in zip(rows, (points * size).numpy(), strict=True):
            poses = np.concatenate([p[:, 0], p[:, 1] - p[:, 0]], 1).tolist()
            if previous is not None:
                saved = previous[row["folder"]]
                if not np.allclose(saved["native_options"], poses, atol=0.002, rtol=0):
                    raise ValueError((row["folder"], seed, poses, saved["native_options"]))
                poses = saved["native_options"]
            row["seeds"][seed] = candidates(poses, protocol["angle_degrees"])
    save_json(OUTPUT / f"{split}-bank.json", dict(protocol=protocol, hashes=fingerprints, rows=rows))
    return [(root, size, scale, r, ref, row) for (r, ref), row in zip(selected, rows, strict=True)]


def initialize():
    global placement, visibility, thresholds
    torch.set_num_threads(1)
    state = torch.load(BASELINE, weights_only=True, map_location=CPU)
    placement = PlacementModel().eval()
    placement.load_state_dict(state["placement"])
    visibility = build_visibility_model().eval()
    visibility.load_state_dict(state["visibility"])
    thresholds = state["report"]["visibility"]["thresholds"]


@lru_cache(maxsize=96)
def cached(path):
    return image(path)


@torch.inference_mode()
def label(task):
    root, size, scale, row, ref, record = task
    body = cached(base_path(root, row))
    cat = row["category"]
    art = cached(root / ref["folder"] / "unoccluded.png")
    (prior,) = target_guides(placement, root, row, ref, size, scale, CPU)
    target = visible_target(
        image(root / row["folder"] / "unoccluded.png"), image(root / row["folder"] / "matte.png")
    )

    def overlap(p):
        layer = affine_fit(art, ref["parts"][0], guide_for(prior, p))
        visible = apply_visibility(visibility, body, layer, cat, CPU, thresholds[cat]["threshold"])
        return silhouette_iou(visible, target)

    return {seed: [overlap(p) for p in poses] for seed, poses in record["seeds"].items()}


def generate(split, workers):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    tasks = prepare(split, read(PROTOCOL))
    print(split, "frozen", len(tasks), flush=True)
    if split == "test":
        from train_orientation_selector import decide

        decide("test")
    with get_context("spawn").Pool(workers, initializer=initialize) as pool:
        labels = []
        for i, scores in enumerate(pool.imap(label, tasks, chunksize=6), 1):
            labels.append(scores)
            if i % 48 == 0:
                print(split, i, flush=True)
    save_json(
        OUTPUT / f"{split}-scores.json",
        dict(bank_sha256=sha256((OUTPUT / f"{split}-bank.json").read_bytes()).hexdigest(), scores=labels),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), nargs="+", default=["train", "validation"]
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    for split in args.split:
        generate(split, args.workers)
