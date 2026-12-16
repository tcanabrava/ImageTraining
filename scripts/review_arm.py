"""Re-render the frozen arm comparison and verify every mask for offline inspection."""

from multiprocessing import get_context

import torch

from arm_data import CONFIG, OUTPUT
import measure_orientation_banks as banks
from measure_palm_anatomy import fresh, digest
from palm_review import alpha, encode, write_review
from refine_palm import projected_guide, two_mark_source
import train_joint_grip as joint


@torch.inference_mode()
def render(task):
    root, row, ref, poses, scores, method = task
    key = row["folder"]
    category = row["category"]
    body = banks.cached(joint.base_path(OUTPUT / "confirmation/flat", row))
    target = banks.visible_target(
        banks.image(root / key / "unoccluded.png"), banks.image(root / key / "matte.png")
    )
    art = banks.cached(root / ref["folder"] / "unoccluded.png")
    source = two_mark_source(ref["parts"][0])
    options = []
    for name in ("track", method):
        layer = banks.affine_fit(art, source, projected_guide(poses[name]))
        visible = banks.apply_visibility(
            banks.visibility, body, layer, category, banks.CPU, banks.thresholds[category]["threshold"]
        )
        if banks.silhouette_iou(visible, target) != scores[name]["visible"]:
            raise ValueError(f"Stale review layer {key} {name}")
        options.append(dict(bits=encode(alpha(visible) >= 128), pose=poses[name], metrics=scores[name]))
    frame = dict(
        key=key,
        seed="42+43",
        body=row["body"],
        view=row["view"],
        motion=row["clip"],
        design=category,
        options=options,
    )
    return frame, encode(alpha(body) >= 128), encode(alpha(target) >= 128)


def review():
    root, size, _, pairs = fresh(joint.read(CONFIG), OUTPUT)
    dest = OUTPUT / "confirmation"
    report = joint.read(dest / "comparison.json")
    path = dest / "predictions.json"
    if digest(path) != report["prediction_sha256"]:
        raise ValueError("Changed predictions")
    predictions = joint.read(path)["records"]
    selected = report["policy"]["selected"]
    scores = {r["folder"]: r for r in joint.read(dest / "frames.json")}
    data = dict(
        size=size,
        baseline="Previous tracker",
        method=selected,
        caption="Automatic fits on flat confirmation clips",
        frames=[],
        masks={},
    )
    tasks = [
        (root, r, ref, predictions[r["folder"]]["poses"], scores[r["folder"]], selected) for r, ref in pairs
    ]
    with get_context("spawn").Pool(5, initializer=banks.initialize) as pool:
        for frame, body, target in pool.imap(render, tasks, chunksize=4):
            key = frame["key"]
            data["frames"].append(frame)
            data["masks"][key.rsplit("/", 1)[0]] = body
            data["masks"][key] = target
    write_review(data, OUTPUT / "review.html")


if __name__ == "__main__":
    review()
