"""Decompose the predicted grip response to artificial shifts across three input channels."""

from itertools import permutations
from statistics import mean

import torch

from center_features import CONFIG, OUTPUT, distinct, stress_offsets
from equipment_fitter.data import save_json
from measure_centers import METHODS, variant
from measure_palm_anatomy import digest, fresh
import palm_features as palm
from train_centers import checkpoint
import train_joint_grip as joint
from train_palm import Palm

# The final seven features are center xy, center minus parent xy, and a 3-way peak code.
CHANNELS = ("patch", "local", "coordinates")


def mix(base, shifted, mask):
    features = base["features"].clone()
    if mask & 2:
        features[..., :-7] = shifted["features"][..., :-7]
    if mask & 4:
        features[..., -7:-3] = shifted["features"][..., -7:-3]
    # The output origin always moves. Only the evidence for correcting it changes.
    return dict(shifted, features=features, native=(shifted if mask & 1 else base)["native"])


def contributions(values):
    totals = {k: 0.0 for k in CHANNELS}
    orders = list(permutations(range(3)))
    for order in orders:
        mask = 0
        for bit in order:
            new = mask | (1 << bit)
            totals[CHANNELS[bit]] += (values[new] - values[mask]) / len(orders)
            mask = new
    return totals


@torch.no_grad()
def probe():
    cfg = joint.read(CONFIG)
    dataset = fresh(cfg, OUTPUT)
    path = OUTPUT / "predictions.json"
    if digest(path) != joint.read(OUTPUT / "comparison.json")["prediction_sha256"]:
        raise ValueError("Prediction bank changed")
    saved = joint.read(path)
    offsets = stress_offsets(distinct(dataset), cfg["stress_radius"])
    result = {name: {} for name in METHODS}
    for encoder in cfg["seeds"]:
        pack = palm.extract(dataset, encoder, True, offsets, 80)
        base = variant(pack, 0)
        model = Palm(pack["features"].shape[-1]).eval()
        for cell, frames in saved["probes"].items():
            seed, init, order = map(int, cell.split("-"))
            if seed != encoder:
                continue
            for name in METHODS:
                state = checkpoint(seed, init, order, name == "shift")
                if digest(state) != saved["hashes"][str(state)]:
                    raise ValueError("Checkpoint changed")
                model.load_state_dict(torch.load(state, weights_only=True, map_location="cpu")["model"])
                grip = model(base, slice(None), False)[:, 0]
                values = []
                for j in range(1, 5):
                    shifted = variant(pack, j)
                    delta = offsets[base["index"], j]
                    response = []
                    for mask in range(8):
                        pred = model(mix(base, shifted, mask), slice(None), False)[:, 0]
                        # Project the learned correction onto the inverse displacement.
                        response.append(
                            float(1 - ((pred - grip) * delta).sum(1).mean() / cfg["stress_radius"] ** 2)
                        )
                    expected = torch.tensor([frames[key][name][j - 1] for key in pack["folders"]])
                    torch.testing.assert_close(pred * dataset[1], expected, atol=1e-4, rtol=0)
                    values.append(response)
                averaged = [mean(column) for column in zip(*values, strict=True)]
                if abs(averaged[0]) > 1e-5:
                    raise ValueError("Moving the output origin alone changed the residual")
                result[name][cell] = dict(total=averaged[-1], **contributions(averaged))
    for name in METHODS:
        result[name]["mean"] = {k: mean(r[k] for r in result[name].values()) for k in ("total", *CHANNELS)}
        print(name, result[name]["mean"], flush=True)
    save_json(OUTPUT / "response.json", result)


if __name__ == "__main__":
    torch.set_num_threads(3)
    probe()
