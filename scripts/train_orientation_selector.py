"""Fit visible-IoU selectors and lock a policy before evaluating test placements."""

import argparse
from hashlib import sha256
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F

from equipment_fitter.data import save_json
from measure_orientation_banks import BANKS, OUTPUT, PROTOCOL, read


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs(split, settings):
    path = OUTPUT / f"{split}-bank.json"
    bank = read(path)
    if bank["protocol"] != settings:
        raise ValueError(f"{split} protocol changed")
    features = []
    metadata = []
    for seed in settings["seeds"]:
        file = OUTPUT / f"{split}-{seed}.pt"
        if digest(file) != bank["hashes"][str(seed)]["features"]:
            raise ValueError("Feature mismatch")
        features.append(torch.load(file, map_location="cpu", weights_only=True))
        metadata.extend(
            dict(seed=seed, **{k: r[k] for k in ("category", "pose", "folder")}) for r in bank["rows"]
        )
    return torch.cat(features), metadata, digest(path)


def labels(split, settings, hash_value):
    data = read(OUTPUT / f"{split}-scores.json")
    if data["bank_sha256"] != hash_value:
        raise ValueError("Labels and bank do not match")
    return torch.tensor([r[str(s)] for s in settings["seeds"] for r in data["scores"]], dtype=torch.float64)


def network(width):
    return nn.Sequential(
        nn.Linear(width, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.25), nn.Linear(64, 2)
    )


def fit(x, y, settings):
    # Regress improvement over the common central candidate, including negative changes.
    torch.manual_seed(42)
    model = network(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, settings["steps"], eta_min=0.00005)
    target = (y[:, 1:] - y[:, :1]).float()
    for _ in range(settings["steps"]):
        idx = torch.randint(len(x), (settings["batch_size"],))
        loss = F.mse_loss(model(x[idx]), target[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    return model.eval()


def choose(gains, margin):
    values, indices = gains.max(1)
    return torch.where(values > margin, indices + 1, 0)


def calibrate():
    cfg = read(PROTOCOL)
    train, _, train_hash = inputs("train", cfg)
    valid, _, valid_hash = inputs("validation", cfg)
    targets = labels("train", cfg, train_hash)
    validation = labels("validation", cfg, valid_hash)
    center = train.mean(0)
    scale = train.std(0).clamp_min(0.01)
    summary = {}
    for name, cols in BANKS.items():
        model = fit((train - center) / scale, targets[:, cols], cfg)
        gains = model((valid - center) / scale).detach()
        observed = validation[:, cols]
        trials = []
        for margin in cfg["margins"]:
            idx = choose(gains, margin)
            value = observed.gather(1, idx[:, None]).mean().item()
            trials.append(dict(margin=margin, visible=value, changes=int((idx != 0).sum())))
        selected = max(trials, key=lambda t: (t["visible"], t["margin"]))
        path = OUTPUT / f"{name}.pt"
        torch.save(dict(model=model.state_dict(), center=center, scale=scale), path)
        summary[name] = dict(selected=selected, trials=trials, sha256=digest(path))
    policy = max(BANKS, key=lambda n: summary[n]["selected"]["visible"])
    save_json(
        OUTPUT / "policy.json",
        dict(settings=cfg, train_hash=train_hash, valid_hash=valid_hash, banks=summary, policy=policy),
    )
    print(policy, summary, flush=True)


@torch.no_grad()
def decide(split):
    path = OUTPUT / "policy.json"
    policy = read(path)
    cfg = policy["settings"]
    x, metadata, bank_hash = inputs(split, cfg)
    for name in BANKS:
        model_path = OUTPUT / f"{name}.pt"
        bank = policy["banks"][name]
        if digest(model_path) != bank["sha256"]:
            raise ValueError("Selector changed after calibration")
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model = network(x.shape[1]).eval()
        model.load_state_dict(state["model"])
        gains = model((x - state["center"]) / state["scale"])
        indices = choose(gains, bank["selected"]["margin"])
        for row, index in zip(metadata, indices.tolist(), strict=True):
            row[name] = index
    save_json(
        OUTPUT / f"{split}-decisions.json",
        dict(bank_sha256=bank_hash, policy_sha256=digest(path), rows=metadata),
    )


def summarize(rows):
    report = dict(count=len(rows), central=mean(r["central"] for r in rows))
    for name in BANKS:
        report[name] = dict(
            visible=mean(r[name]["visible"] for r in rows),
            best=mean(r[name]["best"] for r in rows),
            opportunities=sum(r[name]["best"] > r["central"] for r in rows),
            changed=sum(r[name]["index"] != 0 for r in rows),
            improved=sum(r[name]["visible"] > r["central"] for r in rows),
            worse=sum(r[name]["visible"] < r["central"] for r in rows),
            zero=sum(r[name]["visible"] == 0 for r in rows),
            all_zero=sum(r[name]["best"] == 0 for r in rows),
        )
    return report


def score(split):
    decisions = read(OUTPUT / f"{split}-decisions.json")
    if decisions["policy_sha256"] != digest(OUTPUT / "policy.json"):
        raise ValueError("Unmatched selector policy")
    if decisions["bank_sha256"] != digest(OUTPUT / f"{split}-bank.json"):
        raise ValueError("Decisions no longer match frozen placements")
    policy = read(OUTPUT / "policy.json")
    if policy["settings"] != read(PROTOCOL):
        raise ValueError("Protocol changed after calibration")
    if (
        split != "test"
        and decisions["bank_sha256"] != policy["train_hash" if split == "train" else "valid_hash"]
    ):
        raise ValueError("Calibration bank changed")
    scores = labels(split, policy["settings"], decisions["bank_sha256"])
    rows = []
    for row, values in zip(decisions["rows"], scores.tolist(), strict=True):
        row["central"] = values[1]
        for name, cols in BANKS.items():
            idx = row[name]
            row[name] = dict(index=idx, visible=values[cols[idx]], best=max(values[i] for i in cols))
        rows.append(row)
    report = dict(overall=summarize(rows), bank_sha256=decisions["bank_sha256"])
    for key in ["seed", "category"] + (["pose"] if split == "test" else []):
        report[key] = {
            str(k): summarize([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})
        }
    save_json(OUTPUT / f"{split}-results.json", rows)
    print(split, report["overall"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["calibrate", "decide", "score"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "calibrate":
        calibrate()
        decide("train")
        decide("validation")
    elif args.stage == "decide":
        decide("test")
    else:
        save_json(
            OUTPUT / "comparison.json",
            dict(
                calibration=read(OUTPUT / "policy.json"),
                train=score("train"),
                validation=score("validation"),
                test=score("test"),
            ),
        )
