"""One training example per clean silhouette with two-dimensional arm landmarks and palm axes."""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import palm_features as palm
import palm_projection as projection
import train_dense_palm as dense
import train_joint_grip as joint
import train_palm_anatomy as anatomy
import wrist_features as wrist

CONFIG = Path("configs/blender-palm-arm.json")
OUTPUT = Path("runs/blender-palm-arm")
SIDE = 128
DEPTH = 0.022


def tile(image):
    return np.asarray(image.getchannel("A").resize((SIDE, SIDE), Image.Resampling.BILINEAR))


def interior(image, grip):
    """No boundary within a disk about the grip. Used for training draws and evaluation strata."""
    radius = DEPTH * image.width
    x, y = grip
    k = int(np.ceil(radius)) + 1
    left, top = int(x) - k, int(y) - k
    patch = np.asarray(image.getchannel("A").crop((left, top, left + 2 * k + 1, top + 2 * k + 1)))
    yy, xx = np.indices(patch.shape)
    disk = (xx + left + 0.5 - x) ** 2 + (yy + top + 0.5 - y) ** 2 <= radius**2
    return bool((patch[disk] >= 128).all())


@lru_cache(maxsize=32)
def reference(path):
    return tile(joint.image(path))


def sample(task):
    path, ref, grip = task
    body = joint.image(path)
    return np.stack([tile(body), reference(ref)]), interior(body, grip)


def examples():
    original = palm.cohort("train")
    landmarks = anatomy.labels(
        joint.read(anatomy.CONFIG), [r["folder"] for r, _ in original[-1]], original[1]
    )
    datasets = [
        original,
        wrist.extra(joint.read(wrist.CONFIG)),
        wrist.extra(joint.read(dense.CONFIG), dense.OUTPUT, (576, 2.64)),
        wrist.extra(joint.read(projection.CONFIG), projection.OUTPUT, (576, 2.64)),
    ]
    tasks, points, axes = [], [], []
    for idx, (root, size, scale, pairs) in enumerate(datasets):
        seen = set()
        for i, (r, ref) in enumerate(pairs):
            path = joint.base_path(root, r)
            if path in seen:
                continue
            seen.add(path)
            part = r["parts"][0]
            grip = part["origin"][:2]
            joints = landmarks[i, :3].numpy() if idx == 0 else np.asarray(r["landmarks"][:3]) / size
            tasks.append((path, joint.base_path(root, ref), grip))
            points.append(np.vstack([np.asarray(grip) / size, joints]))
            axes.append(projection.unit_axes(part, size / scale))
        if 2 * len(seen) != len(pairs):
            raise ValueError("Missing or repeated frames")
    if len(tasks) != 14784:
        raise ValueError("Unexpected training set")
    return tasks, points, axes


def collisions(groups, data):
    axes = data["axes"][:, 0, :2].double().numpy()
    angles = np.rad2deg(np.arctan2(axes[:, 1], axes[:, 0]))
    deep = data["deep"].numpy()
    counts = []
    maxima = []
    errors = []
    for group in groups:
        if len(group) < 2:
            continue
        a = angles[group]
        delta = np.abs((a[:, None] - a[None, :] + 180) % 360 - 180)
        counts.append(len(group))
        maxima.append(float(delta.max()))
        # A circular median can be chosen from the observed angles.
        errors.append(float(delta.sum(0).min()))
    return dict(
        groups=len(counts),
        frames=sum(counts),
        interior=sum(int(deep[g].sum()) for g in groups if len(g) > 1),
        max_gap_deg=max(maxima, default=0),
        min_mae_deg=sum(errors) / max(1, sum(counts)),
    )


def audit():
    """Recheck every duplicate pair at original resolution to separate resizing from missing cues."""
    data = torch.load(OUTPUT / "training.pt", map_location="cpu", weights_only=True)
    tasks, points, axes = examples()
    if not torch.equal(
        data["points"], torch.tensor(np.stack(points), dtype=torch.float32)
    ) or not torch.equal(data["axes"], torch.tensor(np.stack(axes), dtype=torch.float32)):
        raise ValueError("Training labels changed")
    small = defaultdict(list)
    for i, pair in enumerate(data["inputs"].numpy()):
        small[sha256(pair.tobytes()).digest()].append(i)
    native = defaultdict(list)
    for group in small.values():
        if len(group) < 2:
            continue
        for i in group:
            path, ref, _ = tasks[i]
            images = [joint.image(p) for p in (path, ref)]
            if not np.array_equal(np.stack([tile(im) for im in images]), data["inputs"][i].numpy()):
                raise ValueError("Stale training pixels")
            key = tuple((im.size, sha256(im.getchannel("A").tobytes()).digest()) for im in images)
            native[key].append(i)
    return dict(
        frames=len(tasks),
        interior=int(data["deep"].sum()),
        tile=collisions(small.values(), data),
        native=collisions(native.values(), data),
    )


def prepare():
    cfg = joint.read(CONFIG)
    tasks, points, axes = examples()
    with get_context("spawn").Pool(4) as pool:
        images, deep = zip(*pool.imap(sample, tasks, chunksize=32))
    data = dict(
        config=cfg,
        inputs=torch.from_numpy(np.stack(images)),
        points=torch.tensor(np.stack(points), dtype=torch.float32),
        axes=torch.tensor(np.stack(axes), dtype=torch.float32),
        deep=torch.tensor(deep),
    )
    OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.save(data, OUTPUT / "training.pt")
    print(len(images), sum(deep), flush=True)


if __name__ == "__main__":
    prepare()
