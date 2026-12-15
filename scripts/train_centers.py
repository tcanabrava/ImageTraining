"""Cross encoder, initialization and sampling seeds, retaining the paired wrist objective."""

import argparse

import torch

import train_joint_grip as joint
from train_wrist import optimize
import wrist_features as wrist
from center_features import CONFIG, OUTPUT, make_augment


def checkpoint(encoder, init, order, shift):
    return OUTPUT / f"{encoder}-{init}-{order}-{'shift' if shift else 'plain'}.pt"


def train(encoder, init, shift):
    cfg = joint.read(CONFIG)
    parent = joint.read(wrist.CONFIG)
    data = torch.load(wrist.OUTPUT / f"training-{encoder}.pt", weights_only=True, map_location="cpu")
    if data["seed"] != encoder or data["config"] != parent:
        raise ValueError("Unexpected wrist cache")
    if shift:
        augment = make_augment(data, cfg)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for order in cfg["seeds"]:
        model = optimize(data, init, 80, "paired", parent, order, augment(order) if shift else None)
        if not shift and encoder == init == order:
            old = torch.load(wrist.OUTPUT / f"{encoder}-paired-80.pt", weights_only=True, map_location="cpu")
            if any(not torch.equal(p, old["model"][k]) for k, p in model.state_dict().items()):
                raise ValueError("Unmatched wrist baseline")
        path = checkpoint(encoder, init, order, shift)
        torch.save(
            dict(
                model=model.state_dict(),
                seed=encoder,
                init=init,
                order=order,
                shift=shift,
                config=cfg,
                wrist=parent,
                parent_sha256=data["parent_sha256"],
            ),
            path,
        )
        print(path, flush=True)


if __name__ == "__main__":
    cfg = joint.read(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=int, choices=cfg["seeds"])
    parser.add_argument("init", type=int, choices=cfg["seeds"])
    parser.add_argument("--shift", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    train(args.encoder, args.init, args.shift)
