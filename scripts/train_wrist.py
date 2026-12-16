"""Cross crop resolution, new matched examples and relative wrist rotation supervision."""

import argparse

import torch
from torch import nn
from torch.nn import functional as F

import train_joint_grip as joint
from train_palm import Palm
from wrist_features import CONFIG, OUTPUT


def rotations(points):
    """Adjacent rows form a pair. Encode relative turns on the unit circle."""
    axis = points[:, 1] - points[:, 0]
    a, b = F.normalize(axis, dim=1, eps=1e-5).reshape(-1, 2, 2).unbind(1)
    return torch.stack([(a * b).sum(1), a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)


def relative_loss(pred, truth):
    # Very short projected axes carry little reliable directional information.
    span = (truth[:, 1] - truth[:, 0]).norm(dim=1).reshape(-1, 2).amin(1)
    error = 1 - (rotations(pred) * rotations(truth)).sum(1)
    return (error * (span / 0.1).clamp(max=1)).mean()


def batches(data, cfg, seed):
    # Retain exactly the original training draws except for the final matched rows.
    base = torch.Generator().manual_seed(seed)
    match = torch.Generator().manual_seed(seed + 1000)
    for _ in range(cfg["steps"]):
        ids = torch.randint(data["original"], (cfg["batch"],), generator=base)
        chosen = torch.randint(len(data["sweeps"]), (cfg["pairs_per_batch"],), generator=match)
        yield ids, data["sweeps"][chosen].flatten()


def optimize(
    data,
    seed,
    side,
    mode,
    cfg,
    order,
    augment=None,
    *,
    transverse_weights=(5, 5),
    auxiliary=None,
    model_factory=Palm,
    spatial_weight=0,
):
    torch.manual_seed(seed)
    model = model_factory(data["features"].shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], eta_min=0.0001)
    inputs = dict(data, native=data["high"] if side == 80 else data["native"])
    if inputs["native"].shape[-2:] != (side, side):
        raise ValueError("Unexpected patch resolution")
    for step, (ids, match) in enumerate(batches(data, cfg, order), 1):
        if mode != "original":
            ids[-len(match) :] = match
        batch = inputs if augment is None else augment(inputs)
        truth = data["truth"][ids]
        if spatial_weight:
            pred, spatial = model.training_prediction(batch, ids, truth)
        else:
            pred = model(batch, ids, False)
        loss = joint.objective(
            pred[:, None],
            pred.new_zeros(len(ids), 1),
            batch["centers"][batch["index"][ids]],
            truth,
            transverse_weights=transverse_weights,
        )
        if mode == "paired":
            loss = loss + cfg["pair_weight"] * relative_loss(pred[-len(match) :], truth[-len(match) :])
        if spatial_weight:
            loss = loss + spatial_weight * spatial
        if auxiliary is not None:
            loss = loss + auxiliary(step, pred, ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 200 == 0:
            print(seed, side, mode, step, loss.item(), flush=True)
    return model


def fit(data, seed, side, mode, cfg):
    model = optimize(data, seed, side, mode, cfg, seed)
    torch.save(
        dict(
            model=model.state_dict(),
            seed=seed,
            side=side,
            mode=mode,
            config=cfg,
            parent_sha256=data["parent_sha256"],
        ),
        OUTPUT / f"{seed}-{mode}-{side}.pt",
    )


if __name__ == "__main__":
    cfg = joint.read(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=cfg["seeds"])
    parser.add_argument("side", type=int, choices=cfg["sides"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    data = torch.load(OUTPUT / f"training-{args.seed}.pt", weights_only=True, map_location="cpu")
    if data["seed"] != args.seed or data["config"] != cfg:
        raise ValueError("Stale training cache")
    for mode in cfg["modes"]:
        fit(data, args.seed, args.side, mode, cfg)
