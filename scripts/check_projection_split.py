"""Check for identical decoded model inputs across local palm training and evaluation."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from multiprocessing import get_context
from statistics import mean

import numpy as np

from equipment_fitter.data import save_json
from measure_palm_anatomy import fresh
import palm_features as palm
from palm_projection import CONFIG, OUTPUT
import train_dense_palm as dense
import train_joint_grip as joint
import train_palm_loss as loss
import wrist_features as wrist


def fingerprint(path):
    return sha256(joint.image_channels(joint.image(path)).tobytes()).digest()


def collisions(groups):
    angles = []
    repeated = [g for g in groups.values() if len(g) > 1]
    for group in repeated:
        for a, b in combinations(group, 2):
            u, v = [np.asarray(z["parts"][0]["axes"][0][:2]) for z in (a, b)]
            cosine = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
            angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
    return dict(
        groups=len(repeated),
        frames=sum(map(len, repeated)),
        pairs=len(angles),
        mean_degrees=mean(angles) if angles else 0.0,
        max_degrees=max(angles, default=0.0),
    )


def split():
    datasets = {
        "original": palm.cohort("train"),
        "wrist": wrist.extra(joint.read(wrist.CONFIG)),
        "expanded": wrist.extra(joint.read(dense.CONFIG), dense.OUTPUT, (576, 2.64)),
        "continuous": wrist.extra(joint.read(CONFIG), OUTPUT, (576, 2.64)),
        "development": fresh(joint.read(loss.CONFIG), loss.OUTPUT),
        "confirmation": fresh(joint.read(CONFIG), OUTPUT),
    }
    fingerprints = {}
    counts = {}
    with get_context("spawn").Pool(4) as pool:
        for name, (root, _, _, pairs) in datasets.items():
            paths = sorted({joint.base_path(root, r) for r, _ in pairs})
            values = dict(zip(paths, pool.imap(fingerprint, paths, chunksize=20), strict=True))
            fingerprints[name] = set(values.values())
            groups = defaultdict(list)
            for row, ref in pairs:
                if row["category"] == "sword":
                    groups[values[joint.base_path(root, row)], ref["folder"]].append(row)
            counts[name] = dict(
                images=len(paths), distinct=len(fingerprints[name]), same_reference=collisions(groups)
            )
    dev = fingerprints.pop("development")
    confirm = fingerprints.pop("confirmation")
    train = set.union(*fingerprints.values())
    overlaps = dict(
        train_development=len(train & dev),
        train_confirmation=len(train & confirm),
        development_confirmation=len(dev & confirm),
    )
    result = dict(counts=counts, training_distinct=len(train), overlap=overlaps)
    print(result, flush=True)
    save_json(OUTPUT / "split.json", result)
    if any(overlaps.values()):
        raise ValueError("Identical model inputs crossed splits")


if __name__ == "__main__":
    split()
