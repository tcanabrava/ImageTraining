"""Train matched single-peak controls for shared palm placement."""

import argparse

import torch
from torch import nn

import train_joint_grip as joint
from palm_features import CONFIG, OUTPUT, cohort
from palm_masks import mask_loss


def read_pack(split, seed, shared, folders, cfg):
    name = "shared" if shared else "item"
    data = torch.load(OUTPUT / f"{split}-{name}-{seed}.pt", weights_only=True, map_location="cpu")
    if (data["folders"], data["seed"], data["shared"], data["config"]) != (folders, seed, shared, cfg):
        raise ValueError("Stale palm features")
    return data


def decode(center, axis, correction, ratio, polar):
    grip = center + 0.05 * correction[:, :2]
    if polar:
        angle = 0.75 * correction[:, 2:3]
        scale = (0.5 * correction[:, 3:4]).clamp(-3, 3).exp()
        side = torch.stack([-axis[:, 1], axis[:, 0]], 1)
        projected = scale * (angle.cos() * axis + angle.sin() * side)
    else:
        projected = axis + 0.12 * correction[:, 2:4]
    return torch.stack([grip, grip + projected * ratio[:, None]], 1)


class Palm(joint.JointGrip):
    """Reuse the patch encoder and MLP, with only four outputs at one peak."""

    def __init__(self, width):
        super().__init__(width)
        self.head[-1] = nn.Linear(128, 4)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, std=0.005)

    def hidden(self, data, idx):
        ids = data["index"][idx]
        detail = self.patch(data["native"][ids, 0].float() / 255)
        context = self.context(data["features"][ids, 0])
        return self.head[:-1](torch.cat([detail, context], 1))

    def forward(self, data, idx, polar):
        ids = data["index"][idx]
        delta = self.head[-1](self.hidden(data, idx))
        parent = data["parent"][ids]
        return decode(data["centers"][ids, 0], parent[:, 1] - parent[:, 0], delta, data["ratio"][idx], polar)


def fit(seed, mode):
    cfg = joint.read(CONFIG)
    dataset = cohort("train")
    folders = [r["folder"] for r, _ in dataset[-1]]
    data = read_pack("train", seed, mode != "item", folders, cfg)
    truth = joint.labels(dataset)
    if mode == "mask":
        masks = torch.load(OUTPUT / "masks.pt", weights_only=True, map_location="cpu")
        if masks["folders"] != folders or masks["config"] != cfg:
            raise ValueError("Stale mask inputs")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = Palm(data["features"].shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], eta_min=0.0001)
    for step in range(1, cfg["steps"] + 1):
        ids = torch.randint(len(truth), (cfg["batch"],), generator=generator)
        pred = model(data, ids, mode in ("polar", "mask"))
        # With one location, the old confidence cross-entropy is identically zero.
        loss = joint.objective(
            pred[:, None], pred.new_zeros(len(ids), 1), data["centers"][data["index"][ids]], truth[ids]
        )
        if mode == "mask" and step > cfg["mask_start"]:
            loss = loss + mask_loss(pred, ids, masks, cfg)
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
                    mode=mode,
                    config=cfg,
                    parent_sha256=data["parent_sha256"],
                ),
                OUTPUT / f"{seed}-{mode}-{step}.pt",
            )
            print(seed, mode, step, loss.item(), flush=True)


if __name__ == "__main__":
    cfg = joint.read(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=cfg["seeds"])
    parser.add_argument("modes", nargs="*", default=cfg["modes"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    for mode in args.modes:
        if mode not in cfg["modes"]:
            parser.error(mode)
        fit(args.seed, mode)
