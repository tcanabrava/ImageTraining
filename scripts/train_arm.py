"""Estimate palm pose from global silhouettes. Compare matched training with and without arm labels."""

import argparse

import torch
from torch import nn
from torch.nn import functional as F

from arm_data import CONFIG, OUTPUT
import train_joint_grip as joint


class Arm(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("grid", joint.grid(32).flatten(1).T)
        self.stem = nn.Sequential(
            nn.Conv2d(2, 16, 5, 4, 2), nn.GroupNorm(4, 16), nn.SiLU(), joint.conv(16, 20)
        )
        self.down = nn.Sequential(joint.conv(20, 32, 2), joint.conv(32, 32))
        self.context = nn.Sequential(
            joint.conv(32, 48, 2), joint.conv(48, 48), joint.conv(48, 48, dilation=2)
        )
        self.up = joint.conv(80, 32)
        self.decode = nn.Sequential(joint.conv(52, 24), joint.conv(24, 24))
        self.head = nn.Conv2d(24, 4, 1)
        self.orientation = nn.Sequential(
            nn.Linear(4 * 24 + 48 * 4 + 8, 160), nn.LayerNorm(160), nn.SiLU(), nn.Linear(160, 11)
        )

    def forward(self, inputs):
        local = self.stem(inputs.float() / 255)
        coarse = self.down(local)
        global_map = self.context(coarse)

        def combine(a, b):
            return torch.cat([a, F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)], 1)

        detail = self.decode(combine(local, self.up(combine(coarse, global_map))))
        logits = self.head(detail).flatten(2)
        prob = logits.softmax(-1)
        pts = prob @ self.grid
        vectors = prob @ detail.flatten(2).transpose(1, 2)
        context = F.adaptive_avg_pool2d(global_map, 2).flatten(1)
        features = torch.cat([vectors.flatten(1), context, pts.flatten(1)], 1)
        result = self.orientation(features)
        return pts, result[:, :9].reshape(-1, 3, 3), result[:, 9:], logits


def objective(model, inputs, target, axes, anatomy):
    points, estimate, direction, logits = model(inputs)
    dist = (model.grid - target[:, :, None]).square().sum(-1)
    heat = (-0.5 * dist / 0.023**2).softmax(-1)
    kl = F.kl_div(logits.log_softmax(-1), heat, reduction="none").sum(-1)
    coord = F.smooth_l1_loss(points, target, beta=0.009, reduction="none").mean(-1)
    losses = 0.25 * kl + 12 * coord
    primary = axes[:, 0, :2]
    prox = F.smooth_l1_loss(direction, F.normalize(primary, dim=1), beta=0.08, reduction="none").mean(1)
    angle = (prox * (primary.norm(dim=1) / 0.6).clamp(max=1)).mean()
    extra = losses[:, 1:].mean() if anatomy else 0.0
    return losses[:, 0].mean() + extra + angle + F.smooth_l1_loss(estimate, axes, beta=0.08)


def checkpoint(seed, mode):
    return OUTPUT / f"{mode}-{seed}.pt"


def fit(seed, mode):
    data = torch.load(OUTPUT / "training.pt", map_location="cpu", weights_only=True)
    cfg = joint.read(CONFIG)
    if data["config"] != cfg:
        raise ValueError("Stale training cache")
    torch.manual_seed(seed)
    model = Arm()
    deep = torch.where(data["deep"])[0]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["steps"], eta_min=0.00008)
    for step in range(1, cfg["steps"] + 1):
        ids = torch.randint(len(data["inputs"]), (cfg["batch"],))
        n = len(ids) // 4
        ids[:n] = deep[torch.randint(len(deep), (n,))]
        loss = objective(model, data["inputs"][ids], data["points"][ids], data["axes"][ids], mode == "arm")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 400 == 0:
            print(seed, mode, step, loss.item(), flush=True)
    torch.save(dict(model=model.state_dict(), seed=seed, mode=mode, config=cfg), checkpoint(seed, mode))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(42, 43))
    parser.add_argument("mode", choices=("arm", "grip"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.seed, args.mode)
