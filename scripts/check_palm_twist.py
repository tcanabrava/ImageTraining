"""Measure response to a wrist-only motion with fixed or changing encoder and crop inputs."""

from collections import defaultdict
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
import palm_features as palm
import train_joint_grip as joint
from measure_palm_anatomy import anatomical, digest, fresh, METHODS
from train_palm_anatomy import CONFIG, OUTPUT


def turn(a, b):
    """Signed image-plane angle from a to b, accounting for wraparound."""
    x, y = a
    u, v = b
    if min(np.hypot(x, y), np.hypot(u, v)) < 1e-8:
        raise ValueError("Degenerate direction")
    return float(np.degrees(np.arctan2(x * v - y * u, x * u + y * v)))


def span(marks):
    return np.subtract(marks[3], marks[-1])


def intervene(data, indices, freeze_patch):
    result = dict(data)
    for k in (("native",) if freeze_patch else ("parent", "features", "centers")):
        result[k] = data[k][indices]
    return result


def crop_at_start(dataset, data, groups):
    """Keep the original sampling window fixed while the wrist moves."""
    root, _, _, pairs = dataset
    settings = joint.read(joint.CONFIG)
    result = dict(data, native=data["native"].clone())
    for ids in groups.values():
        idx = data["index"][ids]
        centers = data["centers"][idx[0]].expand(len(ids), -1, -1)
        images = torch.stack(
            [
                torch.from_numpy(joint.image_channels(joint.image(joint.base_path(root, pairs[i][0]))))
                for i in ids
            ]
        )
        patches = joint.crops(
            images.float() / 255, centers, settings["patch_side"], settings["patch_fraction"]
        )
        result["native"][idx] = (255 * patches).round().byte()
    return result


def silhouette_change(dataset, ids):
    root, _, _, pairs = dataset
    frames = [pairs[i][0] for i in ids]
    x, y = np.round(np.mean([r["parts"][0]["origin"][:2] for r in frames], axis=0)).astype(int)

    def alpha(r):
        img = joint.image(joint.base_path(root, r))
        return np.asarray(img.getchannel("A"))[y - 20 : y + 20, x - 20 : x + 20] >= 128

    return int(np.count_nonzero(alpha(frames[0]) != alpha(frames[-1])))


@torch.no_grad()
def probe():
    cfg = joint.read(CONFIG)
    dataset = fresh(cfg)
    _, size, _, pairs = dataset
    path = OUTPUT / "fresh-predictions.json"
    if digest(path) != joint.read(OUTPUT / "comparison.json")["predictions_sha256"]:
        raise ValueError("Changed predictions")
    saved = joint.read(path)
    groups = defaultdict(list)
    span_errors = []
    for i, (r, _) in enumerate(pairs):
        gt = r["parts"][0]["axes"][0][:2]
        span_errors.append(abs(turn(gt, span(r["landmarks"]))))
        if r["clip"] == "twist":
            groups[r["body"], r["view"], r["category"]].append(i)
    for ids in groups.values():
        ids.sort(key=lambda i: int(pairs[i][0]["pose"].split("-")[-1]))
    records = []
    for seed in cfg["seeds"]:
        data = palm.extract(dataset, seed, True)
        indices = torch.arange(len(data["parent"]))
        for ids in groups.values():
            indices[data["index"][ids]] = data["index"][ids[0]]
        choice = saved["policy"]["selected"][str(seed)]["anatomy"]
        variants = {}
        for name, inputs in (
            ("replay", data),
            ("fixed_window", crop_at_start(dataset, data, groups)),
            ("fixed_patch", intervene(data, indices, True)),
            ("fixed_context", intervene(data, indices, False)),
        ):
            points, _ = anatomical(inputs, seed, choice, cfg, {})
            variants[name] = ((points[:, 1] - points[:, 0]) * size).numpy()
        predictions = saved["records"][str(seed)]
        landmarks = saved["landmarks"][str(seed)]
        for (body, view, category), ids in groups.items():
            first, last = ids[0], ids[-1]
            a, b = pairs[first][0], pairs[last][0]
            if not np.array_equal(a["landmarks"][:3], b["landmarks"][:3]):
                raise ValueError("Arm moved during isolated twist")
            start, end = a["folder"], b["folder"]
            angles = {m: turn(predictions[start][m][2:], predictions[end][m][2:]) for m in METHODS}
            angles["truth"] = turn(a["parts"][0]["axes"][0][:2], b["parts"][0]["axes"][0][:2])
            angles["predicted_span"] = turn(span(landmarks[start]), span(landmarks[end]))
            for name, v in variants.items():
                angles[name] = turn(v[first], v[last])
            if abs(angles.pop("replay") - angles["anatomy"]) > 0.001:
                raise ValueError("Unable to replay wrist rotation")
            records.append(dict(seed=seed, body=body, view=view, category=category, angles=angles))
    result = dict(max_span_error_deg=max(span_errors), records=records)
    for view in cfg["views"]:
        group = [r["angles"] for r in records if r["view"] == view]
        result[view] = {k: mean(r[k] for r in group) for k in group[0]}
        result[view]["changed_pixels"] = [
            silhouette_change(dataset, ids)
            for (_, camera, cat), ids in groups.items()
            if camera == view and cat == "sword"
        ]
        print(view, result[view])
    save_json(OUTPUT / "twist.json", result)


if __name__ == "__main__":
    torch.set_num_threads(3)
    probe()
