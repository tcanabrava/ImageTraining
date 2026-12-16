"""Perturb only the initial direction and compare local recovery with and without hand pixels."""

from statistics import mean

import numpy as np
from PIL import Image
import torch

from equipment_fitter.data import save_json
from measure_palm_anatomy import digest, fresh
from palm_projection import CONFIG, OUTPUT
from refine_palm import load_local, refine
import train_joint_grip as joint
import train_palm_loss as loss


def angles(vector):
    return np.rad2deg(np.arctan2(vector[:, 1], vector[:, 0]))


def distance(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def check():
    root, size, _, pairs = fresh(joint.read(loss.CONFIG), loss.OUTPUT)
    rows = [r for r, _ in pairs if r["category"] == "sword"]
    if len(rows) * 2 != len(pairs):
        raise ValueError("Expected one design per clean image")
    images = [joint.image(joint.base_path(root, r)) for r in rows]
    blank = [Image.new("RGBA", (size, size))] * len(rows)
    silhouettes = []
    for image in images:
        flat = Image.new("RGBA", image.size, (153, 153, 153, 255))
        flat.putalpha(image.getchannel("A"))
        silhouettes.append(flat)
    truth = angles(np.array([r["parts"][0]["axes"][0][:2] for r in rows]))
    path = OUTPUT / "development/predictions.json"
    frozen = joint.read(path)
    if digest(path) != joint.read(OUTPUT / "selection.json")["development_sha256"]:
        raise ValueError("Development changed")
    by_seed = {}
    for seed in joint.read(CONFIG)["seeds"]:
        hashes = {}
        model = load_local("large", seed, hashes)
        if any(frozen["hashes"][k] != v for k, v in hashes.items()):
            raise ValueError("New local checkpoint")
        poses = np.array([frozen["records"][str(seed)][r["folder"]]["baseline"] for r in rows])
        initial = angles(poses[:, 2:])
        result = {}
        for shift in (0, -10, 10, -20, 20):
            c, s = np.cos(np.deg2rad(shift)), np.sin(np.deg2rad(shift))
            perturbed = poses.copy()
            perturbed[:, 2:] = poses[:, 2:] @ [[c, s], [-s, c]]
            result[shift] = {"initial": float(distance(initial + shift, truth).mean())}
            for name, pixels in (("visible", images), ("silhouette", silhouettes), ("blank", blank)):
                _, unit, _ = refine(model, pixels, perturbed)
                estimate = angles(unit)
                result[shift][name] = float(distance(estimate, truth).mean())
                if shift == 0:
                    if name == "visible":
                        base = estimate
                elif name == "visible":
                    result[shift]["motion"] = float(distance(estimate, base).mean())
        by_seed[seed] = result
    metrics = {
        shift: {k: mean(r[shift][k] for r in by_seed.values()) for k in scores}
        for shift, scores in result.items()
    }
    save_json(OUTPUT / "angles.json", dict(frames=len(rows), seeds=by_seed, overall=metrics))
    print(metrics, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    check()
