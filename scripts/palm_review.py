"""Build a self-contained, filterable mask review from every saved confirmation layer."""

import base64
import json
from pathlib import Path
import zlib

import numpy as np

from measure_mpfb_equipment_variations import alpha, silhouette_iou, visible_target
from measure_palm_anatomy import digest
import train_dense_palm as dense
import train_joint_grip as joint


def encode(mask):
    packed = np.packbits(mask).tobytes()
    return base64.b64encode(zlib.compress(packed, 6)).decode("ascii")


def build(source, folder, method, output, baseline="Original paired model"):
    report = joint.read(folder / "comparison.json")
    path = folder / "predictions.json"
    if digest(path) != report["prediction_sha256"]:
        raise ValueError("Prediction hash mismatch")
    predictions = joint.read(path)["records"]
    size = joint.read(source / "frames.json")["size"]
    data = dict(size=size, baseline=baseline, method=method, frames=[], masks={})
    names = ("baseline", method)
    for row in joint.read(folder / "frames.json"):
        key, seed = row["folder"], str(row["seed"])
        body = Path(key).parent.as_posix()
        if body not in data["masks"]:
            data["masks"][body] = encode(alpha(joint.image(source / body / "base.png")) >= 128)
        target = visible_target(
            joint.image(source / key / "unoccluded.png"), joint.image(source / key / "matte.png")
        )
        if key not in data["masks"]:
            data["masks"][key] = encode(alpha(target) >= 128)
        options = []
        for name in names:
            image = joint.image(folder / "review" / f"seed-{seed}" / key / f"{name}.png")
            if silhouette_iou(image, target) != row[name]["visible"]:
                raise ValueError(f"Stale review layer {key} {seed} {name}")
            options.append(
                dict(bits=encode(alpha(image) >= 128), pose=predictions[seed][key][name], metrics=row[name])
            )
        data["frames"].append(
            dict(
                key=key,
                seed=seed,
                body=row["body"],
                view=row["view"],
                motion=row["motion"],
                design=row["category"],
                options=options,
            )
        )
    if len(data["frames"]) != report["observations"]:
        raise ValueError("Incomplete review")
    write_review(data, output)


def write_review(data, output):
    template = Path(__file__).with_suffix(".html").read_text()
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output.write_text(template.replace("/*DATA*/", encoded))
    print(output, len(data["frames"]), "observations", flush=True)


if __name__ == "__main__":
    root = dense.OUTPUT / "confirmation"
    winner = joint.read(root / "comparison.json")["policy"]["selected"]
    build(dense.OUTPUT / "fresh", root, winner, dense.OUTPUT / "review.html")
