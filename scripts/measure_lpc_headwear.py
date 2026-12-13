"""Check the synthetic head locator on the existing LPC walk-cycle folds."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import frame, rgba, save_json, scored_indices
from headwear_fit import estimate_displacements, model_instance
from train_mpfb_headwear import OUTPUT, overlap, translated


SELECTIONS = ("lpc-helmet-probe", "lpc-helmet-holdout-barbuta", "lpc-helmet-holdout-flattop")


def evaluate(root, model, checkpoint):
    data = json.loads((root / "dataset.json").read_text())
    size = tuple(data["frame_size"])
    scores = []
    for sample in data["samples"]:
        if sample["split"] != "val":
            continue
        base = rgba(root / sample["base"])
        target = rgba(root / sample["equipment"])
        images = [frame(base, sample, index, size) for index in range(len(sample["frames"]))]
        reference = sample["reference_frame"]
        tile = frame(target, sample, reference, size)
        alpha = images[reference].getchannel("A")
        _, top, _, _ = alpha.getbbox()
        left, _, right, _ = alpha.crop((0, top, size[0], top + 16)).getbbox()
        center = ((left + right) // 2, top + 0.5)
        silhouette, _ = estimate_displacements(images, reference, center)
        learned, _ = estimate_displacements(images, reference, center, model, pairwise=checkpoint["pairwise"],
                                             motion_weight=checkpoint["motion_weight"])
        for index in scored_indices(target, sample, size):
            expected = frame(target, sample, index, size)
            scores.append({"static": overlap(translated(tile, np.zeros(2)), expected),
                           "silhouette": overlap(translated(tile, silhouette[index]), expected),
                           "learned": overlap(translated(tile, learned[index]), expected)})
    return {"frames": len(scores), "mean": {method: mean(row[method] for row in scores) for method in scores[0]}}


def main():
    torch.set_num_threads(4)
    checkpoint = torch.load(OUTPUT / "headwear.pt", map_location="cpu", weights_only=True)
    model = model_instance(4 if checkpoint["pairwise"] else 2)
    model.load_state_dict(checkpoint["model"])
    report = {name: evaluate(Path("data") / name, model.eval(), checkpoint) for name in SELECTIONS}
    save_json(OUTPUT / "lpc-independence-check.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
