"""Pack or train the visibility experiment for equipment with authored cutouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from equipment_fitter.training import select_device
from mpfb_equipment_learning import CATEGORIES, build_visibility_model
from train_mpfb_equipment_fitting import VisibilityExamples, optimize, read_frames, visibility_thresholds


ROOT = Path("runs/mpfb-equipment-training-full")
PACK = Path("data/equipment-campaign/visibility.npz")
KINDS = ("train", "validation")


def pack(root, output):
    _, _, rows = read_frames(root, grouped=True)
    arrays = {}
    for split in KINDS:
        dataset = VisibilityExamples(root, rows, split)
        if not len(dataset):
            raise ValueError(f"No layered {split} examples.")
        data, _ = dataset[0]
        planes = np.empty((len(dataset), 4, *data.shape[-2:]), dtype=np.uint8)
        categories = np.empty(len(dataset), dtype=np.uint8)
        for index in range(len(dataset)):
            data, target = dataset[index]
            planes[index, :3] = data[:3].numpy()
            planes[index, 3:] = target.numpy()
            categories[index] = int(data[3:, 0, 0].argmax())
        arrays[f"{split}_planes"] = planes
        arrays[f"{split}_categories"] = categories
        print(f"Packed {len(dataset)} {split} masks.", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    output.with_suffix(".tmp").replace(output)


class PackedMasks(Dataset):
    def __init__(self, path, split, use_precut):
        with np.load(path) as arrays:
            self.planes = torch.from_numpy(arrays[f"{split}_planes"])
            self.categories = torch.from_numpy(arrays[f"{split}_categories"])
        self.mix = use_precut and split == "train"
        self.pair = use_precut and split == "validation"

    def __len__(self):
        return len(self.planes) * (2 if self.pair else 1)

    def __getitem__(self, index):
        base_index = index % len(self.planes)
        planes = self.planes[base_index]
        gear, target = planes[2:3], planes[3:4]
        # Half of the augmented inputs retain the original isolated alpha.
        # The paired validation input uses the exact visible alpha as a
        # no-op control. Training also sees partially completed cutouts.
        if self.pair and index >= len(self.planes):
            gear = target
        elif self.mix and torch.rand(()) < 0.5:
            strength = torch.rand(()).mul(0.65).add(0.35)
            gear = torch.lerp(gear.float(), target.float(), strength).round().to(torch.uint8)
        category = torch.zeros((len(CATEGORIES), 1, 1), dtype=torch.uint8)
        category[self.categories[base_index].item()] = 255
        category = category.expand(-1, *gear.shape[-2:])
        return torch.cat((planes[:2], gear, category)), target


def train(args):
    device = select_device(args.device)
    visibility = build_visibility_model().to(device)
    train_set = PackedMasks(args.pack, "train", use_precut=not args.isolated_only)
    validation = PackedMasks(args.pack, "validation", use_precut=True)
    report = optimize(visibility, train_set, validation, args.steps, 12, device, "visibility")
    report["thresholds"] = visibility_thresholds(visibility, validation, device)
    report["validation_includes_precut_pairs"] = True
    report["training_includes_precut_examples"] = not args.isolated_only
    args.output.mkdir(parents=True, exist_ok=True)
    state = {"visibility": {key: value.cpu() for key, value in visibility.state_dict().items()}, "report": report}
    torch.save(state, args.output / "visibility.pt")
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Pack renders from this directory instead of training.")
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--output", type=Path, default=Path("runs/equipment-campaign/precut-visibility"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--isolated-only", action="store_true", help="Train only on uncut equipment inputs.")
    args = parser.parse_args()
    if min(args.threads, args.steps) < 1:
        parser.error("Threads and steps must be positive.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    if args.source:
        pack(args.source, args.pack)
    else:
        train(args)


if __name__ == "__main__":
    main()
