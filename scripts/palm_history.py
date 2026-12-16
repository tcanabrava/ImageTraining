"""Estimate remaining pose errors after capped motion using earlier steps in this clip."""

from pathlib import Path
import numpy as np
import torch

import palm_context as ctx
from measure_palm_anatomy import digest
from train_joint_grip import read

OUTPUT = Path("runs/blender-palm-bend")
CONFIG = Path("configs/blender-palm-bend.json")
MODEL = OUTPUT / "history.pt"
FIELDS = (*ctx.FIELDS, "steps", "outline_change")
BOUNDARIES = (*ctx.BOUNDARIES, ctx.BOUNDARIES[-1] + 12, ctx.BOUNDARIES[-1] + 12 + 324)


def describe(poses, images, grip, axis):
    """One uninterrupted clip. Pad missing history by repeating the first observation."""
    current = ctx.describe(poses, images, grip, axis)
    # Differences of normalized grip coordinates and unit axes over the last three steps.
    marks = current[:, :4]
    steps = np.diff(np.pad(marks, ((3, 0), (0, 0)), mode="edge"), axis=0)
    history = np.column_stack([steps[j : j + len(marks)] for j in range(3)])
    # Compare both outlines in the *same* crop around the current estimated grip.
    change = []
    for t, (pose, im) in enumerate(zip(poses, images, strict=True)):

        def patch(frame):
            return ctx.crop(frame.getchannel("A"), pose[:2], im.width * 0.30, 18, np.array([1.0, 0.0]))

        change.append((patch(im) - patch(images[max(0, t - 1)])) / 3)
    return np.column_stack((current, history, np.stack(change)))


def load(hashes):
    record = read(OUTPUT / "training.json")
    hashes[str(MODEL)] = digest(MODEL)
    if hashes[str(MODEL)] != record.pop("model"):
        raise ValueError("Changed history model")
    saved = torch.load(MODEL, map_location="cpu", weights_only=True)
    if saved["meta"] != record or record["context"] != digest(ctx.MODEL):
        raise ValueError("Inconsistent history training data")
    return saved["models"]


def predict(models, name, features):
    model = models[name]
    return ctx.predict(model, features[:, : model["examples"].shape[1]])
