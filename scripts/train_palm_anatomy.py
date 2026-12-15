"""Auxiliary prediction of right arm and hand landmarks from the same shared palm features."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import palm_features as palm
import train_joint_grip as joint
from train_palm import Palm, decode, read_pack

OUTPUT = Path("runs/blender-anatomy")
CONFIG = Path("configs/blender-anatomy.json")


def labels(cfg, folders, size):
    records = {}
    for profile in sorted({Path(key).parts[0] for key in folders}):
        data = joint.read(OUTPUT / f"{profile}.json")
        if data["size"] != size or data["landmarks"] != cfg["landmarks"] or data["max_error_px"] > 0.02:
            raise ValueError(f"Inconsistent landmarks for {profile}")
        records.update(data["records"])
    keys = [str(Path(f).parent) for f in folders]
    if set(keys) != set(records):
        raise ValueError("Missing or unexpected landmark records")
    return torch.tensor([records[k] for k in keys], dtype=torch.float32) / size


class Anatomy(Palm):
    def __init__(self, width, count):
        super().__init__(width)
        self.landmarks = nn.Linear(128, 2 * count)
        nn.init.normal_(self.landmarks.weight, std=0.005)
        nn.init.zeros_(self.landmarks.bias)

    def forward(self, data, idx):
        ids = data["index"][idx]
        center = data["centers"][ids, 0]
        parent = data["parent"][ids]
        hidden = self.hidden(data, idx)
        points = decode(center, parent[:, 1] - parent[:, 0], self.head[-1](hidden), data["ratio"][idx], False)
        landmarks = center[:, None] + 0.05 * self.landmarks(hidden).reshape(len(ids), -1, 2)
        return points, landmarks


def anatomical_loss(pred, truth):
    # Include the short knuckle span explicitly so the long arm does not dominate orientation.
    position = F.smooth_l1_loss(pred, truth, beta=0.01)
    span = F.smooth_l1_loss(pred[:, 3] - pred[:, -1], truth[:, 3] - truth[:, -1], beta=0.005)
    return 20 * position + 40 * span


def fit(seed):
    cfg = joint.read(CONFIG)
    parent_cfg = joint.read(palm.CONFIG)
    dataset = palm.cohort("train")
    folders = [r["folder"] for r, _ in dataset[-1]]
    data = read_pack("train", seed, True, folders, parent_cfg)
    truth = joint.labels(dataset)
    marks = labels(cfg, folders, dataset[1])
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = Anatomy(data["features"].shape[-1], len(cfg["landmarks"]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], eta_min=0.0001)
    for step in range(1, cfg["steps"] + 1):
        ids = torch.randint(len(truth), (cfg["batch"],), generator=generator)
        pred, lm = model(data, ids)
        loss = joint.objective(
            pred[:, None], pred.new_zeros(len(ids), 1), data["centers"][data["index"][ids]], truth[ids]
        )
        loss = loss + cfg["landmark_weight"] * anatomical_loss(lm, marks[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step in cfg["checkpoints"]:
            torch.save(
                dict(
                    model=model.state_dict(),
                    seed=seed,
                    step=step,
                    config=cfg,
                    palm_config=parent_cfg,
                    parent_sha256=data["parent_sha256"],
                ),
                OUTPUT / f"{seed}-anatomy-{step}.pt",
            )
            print(seed, step, loss.item(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=joint.read(CONFIG)["seeds"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    fit(args.seed)
