"""Generate held-body placement errors for the rendered-candidate selector."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch

from equipment_fitter.data import save_json
import train_attachment_shortlists as attachment
import train_joint_grip as joint
from measure_orientation_banks import PROTOCOL, candidates, training_indices

OUTPUT = Path("runs/blender-visual-selector")
CONFIG = Path("configs/blender-visual-selector.json")


def partition(pairs, groups, fold):
    bodies = {r["body"] for r, _ in pairs}
    if set().union(*groups) != bodies or sum(map(len, groups)) != len(bodies):
        raise ValueError("Body folds must be a disjoint cover")
    held = set(groups[fold])
    return [i for i, (r, _) in enumerate(pairs) if r["body"] not in held]


def run(fold, seed):
    cfg = joint.read(CONFIG)
    protocol = joint.read(PROTOCOL)
    settings = joint.read(joint.CONFIG)
    settings.update(steps=cfg["joint_steps"])
    base = joint.read(settings["parent"])
    root, size, scale, pairs = joint.cohort("train", settings)
    valid = joint.cohort("validation", settings)
    training = partition(pairs, cfg["held_bodies"], fold)
    held = [
        i
        for i in training_indices(pairs, protocol["training_phase_stride"])
        if pairs[i][0]["body"] in cfg["held_bodies"][fold]
    ]
    if not held or set(training) & set(held) or seed not in protocol["seeds"]:
        raise ValueError("Invalid training split")
    folder = OUTPUT / f"fold-{fold}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    _, _, rows = joint.read_frames(root, grouped=True)
    datasets = [
        attachment.Examples(root, size, rows, split, base[split + "_designs"])
        for split in ("train", "validation")
    ]
    if [r["folder"] for r in datasets[0].metadata] != [r["folder"] for r, _ in pairs]:
        raise ValueError("Example order changed")
    # Keep decoded tiles in memory for repeated random draws.
    train = [datasets[0][i] for i in training]
    validation = [datasets[1][i] for i in range(len(datasets[1]))]
    report = {
        "train": sorted({pairs[i][0]["body"] for i in training}),
        "held": cfg["held_bodies"][fold],
        "train_rows": len(training),
        "held_rows": len(held),
        "seed": seed,
    }
    for name in ("heatmap", "axis"):
        dest = folder / name
        dest.mkdir(exist_ok=True)
        initial = folder / "heatmap/attachment.pt" if name == "axis" else None
        report[name] = attachment.fit(
            train, validation, size, {**base, "steps": cfg[name + "_steps"]}, seed, dest, initial
        )
        save_json(folder / "training.json", report)
    path = folder / "axis/attachment.pt"
    parent = attachment.RelativeAxisHeatmaps().eval()
    parent.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])

    def subset(indices):
        return root, size, scale, [pairs[i] for i in indices]

    data = subset(training)
    joint.fit(
        joint.extract(parent, data, settings),
        joint.extract(parent, valid, settings),
        joint.labels(data),
        joint.labels(valid),
        "native",
        settings,
        seed,
        folder,
        sha256(path.read_bytes()).hexdigest(),
    )
    state = torch.load(folder / "native.pt", weights_only=True, map_location="cpu")
    model = joint.JointGrip(state["width"])
    model.load_state_dict(state["model"])
    _, points, _ = joint.infer(model, joint.extract(parent, subset(held), settings), "native")
    predictions = {}
    for i, p in zip(held, points * size, strict=True):
        pose = torch.cat((p[:, 0], p[:, 1] - p[:, 0]), 1).tolist()
        predictions[pairs[i][0]["folder"]] = candidates(pose, protocol["angle_degrees"])
    save_json(folder / "predictions.json", predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=(0, 1))
    parser.add_argument("seed", type=int, choices=(42, 43))
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.fold, args.seed)
