"""Cross longer training and more rotation pairs on the original pooled network."""

import argparse

import torch

from equipment_fitter.data import save_json
import measure_dense_palm as measure
from measure_palm_anatomy import digest, fresh, load
from measure_palm_loss import poses, score
from palm_sampling import extract
import train_dense_palm as dense
import train_joint_grip as joint
from train_palm import Palm
import train_palm_loss as loss
from train_wrist import optimize
import wrist_features as wrist

OUT = dense.OUTPUT / "schedule"
FACTORS = ("steps", "pairs_per_batch")


def settings(key):
    return {**joint.read(wrist.CONFIG), key: joint.read(dense.CONFIG)[key]}


def train(seed):
    data = dense.training(seed)
    OUT.mkdir(exist_ok=True, parents=True)
    for key in FACTORS:
        cfg = settings(key)
        model = optimize(data, seed, 80, "paired", cfg, seed)
        torch.save(
            dict(model=model.state_dict(), seed=seed, config=cfg, parent_sha256=data["parent_sha256"]),
            OUT / f"{seed}-{key}.pt",
        )


@torch.no_grad()
def evaluate():
    cfg = joint.read(loss.CONFIG)
    dataset = fresh(cfg, loss.OUTPUT)
    estimates, hashes = {}, {}
    for seed in cfg["seeds"]:
        pack = extract(dataset, seed)
        estimates[seed] = {}
        for name in ("baseline", *FACTORS, "pooled_original"):
            if name in FACTORS:
                state = load(OUT / f"{seed}-{name}.pt", pack, seed, hashes)
                if state["config"] != settings(name):
                    raise ValueError("Schedule changed")
                model = Palm(pack["features"].shape[-1]).eval()
                model.load_state_dict(state["model"])
            else:
                model = measure.trained(name, pack, seed, hashes)
            estimates[seed][name] = model(pack, slice(None), False)
    records = poses(dataset, estimates)
    path = OUT / "predictions.json"
    save_json(path, dict(records=records, hashes=hashes))
    _, report = score(dataset, records, cfg["motions"], OUT, digest(path))
    old = joint.read(dense.OUTPUT / "original/comparison.json")
    for name in ("baseline", "pooled_original"):
        if report["overall"][name] != old["overall"][name]:
            raise ValueError("Schedule control changed")
    save_json(OUT / "comparison.json", report)
    print(report["overall"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, choices=joint.read(dense.CONFIG)["seeds"])
    args = parser.parse_args()
    if args.train is not None:
        torch.set_num_threads(2)
        train(args.train)
    else:
        torch.set_num_threads(3)
        evaluate()
