"""Re-render the frozen arm comparison and verify every mask for offline inspection."""

import argparse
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
    root, dest, row, ref, poses, scores, names = task
    key = row["folder"]
    category = row["category"]
    body = banks.cached(joint.base_path(dest / "flat", row))
    target = banks.visible_target(
        banks.image(root / key / "unoccluded.png"), banks.image(root / key / "matte.png")
    )
    art = banks.cached(root / ref["folder"] / "unoccluded.png")
    source = two_mark_source(ref["parts"][0])
    options = []
    for name in names:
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


def review(consensus=False, routed=False, residual=False):
    if residual:
        import palm_residual

        config, output = palm_residual.CONFIG, palm_residual.OUTPUT
    elif routed:
        import palm_consensus

        config, output = palm_consensus.ROUTING_CONFIG, palm_consensus.ROUTING_OUTPUT
    elif consensus:
        import palm_consensus

        config, output = palm_consensus.CONFIG, palm_consensus.OUTPUT
    else:
        config, output = CONFIG, OUTPUT
    root, size, _, pairs = fresh(joint.read(config), output)
    dest = output / ("fresh-test" if consensus or routed or residual else "confirmation")
    report = joint.read(dest / "comparison.json")
    path = dest / "predictions.json"
    if digest(path) != report["prediction_sha256"]:
        raise ValueError("Changed predictions")
    predictions = joint.read(path)["records"]
    if residual:
        names = ("routed", "residual")
    elif routed:
        names = ("fallback_global", "routed")
    elif consensus:
        names = ("fallback_global", "arc")
    else:
        names = ("track", report["policy"]["selected"])
    scores = {r["folder"]: r for r in joint.read(dest / "frames.json")}
    data = dict(
        size=size,
        baseline="Interior fallback" if consensus or routed else "Previous tracker",
        method=(
            "Joint blend with curve correction" if routed else "Curve correction" if consensus else names[1]
        ),
        caption="Automatic fits on flat confirmation clips",
        frames=[],
        masks={},
    )
    if residual:
        data.update(baseline="Joint blend with curve correction", method="Silhouette residual correction")
    tasks = [
        (root, dest, r, ref, predictions[r["folder"]]["poses"], scores[r["folder"]], names)
        for r, ref in pairs
    ]
    with get_context("spawn").Pool(5, initializer=banks.initialize) as pool:
        for frame, body, target in pool.imap(render, tasks, chunksize=4):
            key = frame["key"]
            if consensus or routed or residual:
                item = predictions[key]
                frame.update(review="Flagged" if item["review"] else "Unflagged", risk=item["review_score"])
            data["frames"].append(frame)
            data["masks"][key.rsplit("/", 1)[0]] = body
            data["masks"][key] = target
    write_review(data, output / "review.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--consensus", action="store_true")
    group.add_argument("--routed", action="store_true")
    group.add_argument("--residual", action="store_true")
    review(**vars(parser.parse_args()))
