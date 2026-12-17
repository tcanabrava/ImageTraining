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


def review(
    consensus=False,
    routed=False,
    residual=False,
    context=False,
    bidirectional=False,
    bounded=False,
    coast=False,
    cap=False,
    history=False,
    paired=False,
    lookahead=False,
    hidden=False,
    grip_residual=False,
    geometry=False,
    radial=None,
    skeleton=None,
    shoulder=False,
):
    with_review = (
        consensus
        or routed
        or residual
        or context
        or bidirectional
        or bounded
        or coast
        or cap
        or history
        or paired
        or lookahead
        or hidden
        or grip_residual
        or geometry
        or radial
        or skeleton
        or shoulder
    )
    if shoulder:
        import confirm_shoulder

        config, output = confirm_shoulder.CONFIG, confirm_shoulder.ROOT
        names = ("local", "shoulder")
        labels = ("Local elbow search", "Shoulder retry")
    elif skeleton:
        import palm_radial
        from solve_skeleton import ROOT

        config, output = palm_radial.CONFIG, palm_radial.OUTPUT
        names = ("geometry", skeleton)
        labels = ("Geometry correction", skeleton.replace("_", " ").capitalize())
    elif radial:
        import palm_radial

        config, output = palm_radial.CONFIG, palm_radial.OUTPUT
        names = ("geometry", radial)
        labels = ("Geometry correction", radial.capitalize())
    elif grip_residual or geometry:
        import palm_gripgate

        config, output = palm_gripgate.CONFIG, palm_gripgate.OUTPUT
        names = ("lookahead", "geometry" if geometry else "grip_residual")
        labels = ("Two-way correction", "Geometry correction" if geometry else "Grip correction")
    elif lookahead or hidden:
        import palm_lookahead

        config, output = palm_lookahead.CONFIG, palm_lookahead.OUTPUT
        names = ("paired", "lookahead")
        labels = ("Forward correction", "Learned two-way correction")
        if hidden:
            names = ("cut", "lookahead")
            labels = ("Before the wrist reappears", "After the wrist reappears")
    elif paired:
        import train_wristpair

        config, output = train_wristpair.CONFIG, train_wristpair.OUTPUT
        names = ("history", "paired")
        labels = ("Motion history", "Paired wrist training")
    elif history:
        import palm_history

        config, output = palm_history.CONFIG, palm_history.OUTPUT
        names = ("cap", "history")
        labels = ("Capped slowdown correction", "Motion history")
    elif cap:
        import measure_cap

        config, output = measure_cap.CONFIG, measure_cap.OUTPUT
        names = ("bounded", "cap")
        labels = ("Bounded pace", "Capped slowdown correction")
    elif coast:
        import measure_restart

        config, output = measure_restart.CONFIG, measure_restart.OUTPUT
        names = ("bounded_short", "coast")
        labels = ("Bounded pace", "Continue through slowdown")
    elif bounded:
        import measure_bounded

        config, output = measure_bounded.CONFIG, measure_bounded.OUTPUT
        names = ("pause", "bounded")
        labels = ("Previous slowdown rule", "Bounded pace correction")
    elif bidirectional:
        import bidirectional_palm

        config, output = bidirectional_palm.CONFIG, bidirectional_palm.OUTPUT
        names = ("pause", "bidirectional")
        labels = ("Previous slowdown rule", "Bidirectional correction")
    elif context:
        import palm_context

        config, output = palm_context.CONFIG, palm_context.OUTPUT
        names = ("residual", "context")
        labels = ("Silhouette residual correction", "Separate pose corrections")
    elif residual:
        import palm_residual

        config, output = palm_residual.CONFIG, palm_residual.OUTPUT
        names = ("routed", "residual")
        labels = ("Joint blend with curve correction", "Silhouette residual correction")
    elif routed:
        import palm_consensus

        config, output = palm_consensus.ROUTING_CONFIG, palm_consensus.ROUTING_OUTPUT
        names = ("fallback_global", "routed")
        labels = ("Interior fallback", "Joint blend with curve correction")
    elif consensus:
        import palm_consensus

        config, output = palm_consensus.CONFIG, palm_consensus.OUTPUT
        names = ("fallback_global", "arc")
        labels = ("Interior fallback", "Curve correction")
    else:
        config, output = CONFIG, OUTPUT
    cfg = joint.read(config)
    root, size, _, pairs = fresh(cfg, output)
    if coast:
        pairs = [(r, ref) for r, ref in pairs if int(r["pose"].split("-")[-1]) < cfg["prefix"]]
    dest = output / ("fresh-test" if with_review else "confirmation")
    results = output / "hidden" if hidden else dest
    if skeleton:
        output = ROOT
        results = output / "fresh-test"
    report = joint.read(results / "comparison.json")
    path = results / "predictions.json"
    if digest(path) != report["prediction_sha256"]:
        raise ValueError("Changed predictions")
    predictions = joint.read(path)["records"]
    if not with_review:
        names = ("track", report["policy"]["selected"])
        labels = ("Previous tracker", names[1])
    scores = {r["folder"]: r for r in joint.read(results / "frames.json")}
    if hidden:
        pairs = [(r, ref) for r, ref in pairs if r["folder"] in predictions]
        if len(pairs) != report["layers"]:
            raise ValueError("Missing hidden layers")
    data = dict(
        size=size,
        baseline=labels[0],
        method=labels[1],
        caption=(
            "Same hidden frame with two lookahead windows"
            if hidden
            else "Automatic fits on flat confirmation clips"
        ),
        frames=[],
        masks={},
    )
    tasks = [
        (root, dest, r, ref, predictions[r["folder"]]["poses"], scores[r["folder"]], names)
        for r, ref in pairs
    ]
    with get_context("spawn").Pool(5, initializer=banks.initialize) as pool:
        for frame, body, target in pool.imap(render, tasks, chunksize=4):
            key = frame["key"]
            if with_review and not hidden and not skeleton and not shoulder:
                item = predictions[key]
                frame.update(review="Flagged" if item["review"] else "Unflagged", risk=item["review_score"])
            data["frames"].append(frame)
            data["masks"][key.rsplit("/", 1)[0]] = body
            data["masks"][key] = target
    filename = "hidden.html" if hidden else "review.html"
    if geometry or radial:
        filename = f"{radial or 'geometry'}.html"
    if skeleton:
        filename = f"equipment-{skeleton}.html"
        data["caption"] = "Silhouette reconstruction on hook and sweep"
    if shoulder:
        data["caption"] = "Shoulder confirmation on lunge and return"
    write_review(data, output / filename)
    if grip_residual or geometry or radial:
        from report_gripgate import paired_frames

        _, groups = paired_frames(fresh(cfg, output), cfg)
        keys = groups["hidden"]
        frames = [frame for frame in data["frames"] if frame["key"] in keys]
        masks = keys | {key.rsplit("/", 1)[0] for key in keys}
        write_review(
            dict(
                data,
                caption="Grip correction before the wrist exits diverge",
                frames=frames,
                masks={key: data["masks"][key] for key in sorted(masks)},
            ),
            output / (f"{radial or 'geometry'}-hidden.html" if geometry or radial else "hidden.html"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--consensus", action="store_true")
    group.add_argument("--routed", action="store_true")
    group.add_argument("--residual", action="store_true")
    group.add_argument("--context", action="store_true")
    group.add_argument("--bidirectional", action="store_true")
    group.add_argument("--bounded", action="store_true")
    group.add_argument("--coast", action="store_true")
    group.add_argument("--cap", action="store_true")
    group.add_argument("--history", action="store_true")
    group.add_argument("--paired", action="store_true")
    group.add_argument("--lookahead", action="store_true")
    group.add_argument("--hidden", action="store_true")
    group.add_argument("--grip-residual", action="store_true")
    group.add_argument("--geometry", action="store_true")
    group.add_argument("--radial", choices=("axis", "rays", "combined", "wide", "relative", "adaptive"))
    group.add_argument("--skeleton", choices=("independent", "skeleton", "regularized", "grip_only"))
    group.add_argument("--shoulder", action="store_true")
    review(**vars(parser.parse_args()))
