"""Compare rendered-candidate selectors with in-sample and held-body proposal errors."""

import argparse

import torch
from torch import nn
from torch.nn import functional as F

from crossfit_attachments import OUTPUT, CONFIG
from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from train_orientation_selector import choose, digest, summarize

SOURCES = ("train", "held")


def inputs(split):
    root = OUTPUT if split == "held" else banks.OUTPUT
    path = root / f"{split}-bank.json"
    bank = banks.read(path)
    data = torch.load(OUTPUT / f"{split}.pt", map_location="cpu", weights_only=True)
    if data["bank_sha256"] != digest(path) or data["config"] != banks.read(CONFIG):
        raise ValueError(f"{split} inputs changed")
    seeds = bank["protocol"]["seeds"]
    if any(list(r["seeds"]) != list(map(str, seeds)) for r in bank["rows"]):
        raise ValueError("Unexpected predictor order")
    rows = [
        dict(seed=s, **{k: r[k] for k in ("category", "folder", "pose")}) for s in seeds for r in bank["rows"]
    ]
    if data["images"].shape[:2] != (len(rows), 7):
        raise ValueError("Unexpected input dimensions")
    return data["images"], rows, data["bank_sha256"]


def labels(split, bank_hash):
    root = OUTPUT if split == "held" else banks.OUTPUT
    data = banks.read(root / f"{split}-scores.json")
    if data["bank_sha256"] != bank_hash:
        raise ValueError("Unmatched labels")
    return torch.tensor(
        [row[str(s)] for s in banks.read(banks.PROTOCOL)["seeds"] for row in data["scores"]],
        dtype=torch.float64,
    )


class Selector(nn.Module):
    """Score each body/candidate pair independently of the other alternatives."""

    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(3, 12), (12, 16), (16, 24), (24, 32)]:
            layers.extend([nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(4, b), nn.SiLU()])
        self.score = nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(288, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
            nn.Sigmoid(),
        )

    def forward(self, images):
        masks = images[:, 2:, None]
        body = images[:, None, :2].expand(-1, masks.shape[1], -1, -1, -1)
        batch = torch.cat((body, masks), 2).flatten(0, 1).float() / 255
        return self.score(batch).reshape(len(images), -1)


def fit(images, y, cfg):
    torch.manual_seed(cfg["selector_seed"])
    net = Selector()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["selector_steps"], eta_min=0.0001)
    for step in range(cfg["selector_steps"]):
        indices = torch.randint(len(images), (cfg["batch_size"],))
        x = images[indices]
        flip = torch.rand(len(x), 1, 1, 1) < 0.5
        pred = net(torch.where(flip, x.flip(-1), x))
        error = pred - y[indices].float()
        loss = error.square().mean() + 4 * (error - error[:, 1:2]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 100 == 0:
            print(step + 1, loss.item(), flush=True)
    return net.eval()


@torch.no_grad()
def predict(net, images):
    return torch.cat([net(x) for x in images.split(32)])


def decisions(pred, cols, margin):
    estimates = pred[:, cols]
    return choose(estimates[:, 1:] - estimates[:, :1], margin)


def calibrate(source):
    cfg = banks.read(CONFIG)
    x, _, train_hash = inputs(source)
    model = fit(x, labels(source, train_hash), cfg)
    path = OUTPUT / f"{source}-selector.pt"
    torch.save(model.state_dict(), path)
    valid, _, valid_hash = inputs("validation")
    y = labels("validation", valid_hash)
    predictions = predict(model, valid)
    best, trials = select_policy(predictions, y)
    policy = dict(
        source=source,
        bank=best,
        banks=trials,
        sha256=digest(path),
        train_hash=train_hash,
        valid_hash=valid_hash,
        settings=cfg,
    )
    save_json(OUTPUT / f"{source}-policy.json", policy)
    print(source, best, trials[best]["selected"], flush=True)


def select_policy(predictions, y):
    trials = {}
    for name, cols in banks.BANKS.items():
        scores = []
        for margin in banks.read(banks.PROTOCOL)["margins"]:
            idx = decisions(predictions, cols, margin)
            value = y[:, cols].gather(1, idx[:, None]).mean().item()
            scores.append(dict(margin=margin, visible=value, changes=int((idx != 0).sum())))
        trials[name] = dict(selected=max(scores, key=lambda r: (r["visible"], r["margin"])), trials=scores)
    best = max(trials, key=lambda name: trials[name]["selected"]["visible"])
    return best, trials


def freeze(split):
    x, metadata, bank_hash = inputs(split)
    for source in SOURCES:
        policy_path = OUTPUT / f"{source}-policy.json"
        policy = banks.read(policy_path)
        path = OUTPUT / f"{source}-selector.pt"
        if digest(path) != policy["sha256"] or policy["settings"] != banks.read(CONFIG):
            raise ValueError("Changed selector")
        model = Selector()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        predictions = predict(model.eval(), x)
        if split == "validation" and bank_hash != policy["valid_hash"]:
            raise ValueError("Validation placements changed")
        choices = {
            name: decisions(predictions, cols, policy["banks"][name]["selected"]["margin"]).tolist()
            for name, cols in banks.BANKS.items()
        }
        save_json(
            OUTPUT / f"{split}-{source}-choices.json",
            dict(
                bank_sha256=bank_hash,
                policy_sha256=digest(policy_path),
                choices=choices,
                metadata=metadata,
                unguarded={
                    name: decisions(predictions, cols, 0).tolist() for name, cols in banks.BANKS.items()
                },
            ),
        )


def score(split, source):
    decision = banks.read(OUTPUT / f"{split}-{source}-choices.json")
    policy = OUTPUT / f"{source}-policy.json"
    if decision["policy_sha256"] != digest(policy):
        raise ValueError("Changed policy")
    scores = labels(split, decision["bank_sha256"])
    rows = decision["metadata"]
    for i, (r, y) in enumerate(zip(rows, scores.tolist(), strict=True)):
        r["central"] = y[1]
        for name, cols in banks.BANKS.items():
            idx = decision["choices"][name][i]
            r[name] = dict(index=idx, visible=y[cols[idx]], best=max(y[k] for k in cols))
    result = dict(overall=summarize(rows))
    result["without_margin"] = {
        name: scores[:, cols].gather(1, torch.tensor(decision["unguarded"][name])[:, None]).mean().item()
        for name, cols in banks.BANKS.items()
    }
    for key in ["seed", "category"] + (["pose"] if split == "test" else []):
        result[key] = {
            str(v): summarize([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})
        }
    print(split, source, result["overall"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*SOURCES, "evaluate"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.stage == "evaluate":
        for split in ("validation", "test"):
            freeze(split)
        save_json(
            OUTPUT / "comparison.json",
            {
                source: dict(
                    policy=banks.read(OUTPUT / f"{source}-policy.json"),
                    validation=score("validation", source),
                    test=score("test", source),
                )
                for source in SOURCES
            },
        )
    else:
        calibrate(args.stage)
