"""Replay the clip fitter on the older native styles and verify fresh output layers."""

import argparse
from collections import defaultdict
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
from fit_temporal_palm import fit
import measure_orientation_banks as banks
from measure_palm_anatomy import fresh
import palm_features as palm
import palm_projection as previous
from temporal_palm import CONFIG, OUTPUT
import train_joint_grip as joint


def check(dataset, stage, *, output=OUTPUT, method="selected"):
    root, _, _, pairs = dataset
    dest = output / stage
    subdir = f"cli-{method}" if method in ("joint", "shared", "geometry") else "cli"
    groups = defaultdict(list)
    if stage == "replay":
        saved = joint.read(previous.OUTPUT / "replay/validation/frames.json")
        legacy = defaultdict(list)
        for r in saved:
            legacy[r["folder"]].append(r["relative"]["visible"])
        for r, ref in pairs:
            if method != "selected" and r["style"] == "studio":
                continue
            groups[r["style"], ref["folder"], r["clip"]].append((r, ref))
    else:
        # Fixed subset across every camera and motion, with both designs.
        predictions = joint.read(dest / "predictions.json")["records"]
        for r, ref in pairs:
            if r["body"] == "fresh-0":
                for style in (("flat",) if method != "selected" else ("studio", "flat")):
                    groups[style, ref["folder"], r["clip"]].append((r, ref))
    scores = defaultdict(list)
    delta = defaultdict(list)
    for (style, reference, clip), frames in groups.items():
        frames.sort(key=lambda pair: int(pair[0]["pose"].split("-")[-1]))
        folder = dest / subdir / style / reference / clip
        ref = frames[0][1]
        source = ref["parts"][0]
        body = dest / "flat" if stage != "replay" and style == "flat" else root
        paths = [joint.base_path(body, r) for r, _ in frames]
        result = fit(
            joint.base_path(body, ref),
            root / reference / "unoccluded.png",
            paths,
            source["origin"][:2],
            np.add(source["origin"][:2], source["axes"][0][:2]).tolist(),
            ref["category"],
            "studio" if style == "studio" else "flat",
            folder,
            method=method,
        )
        for (r, _), row in zip(frames, result["frames"], strict=True):
            key = r["folder"]
            layer = joint.image(folder / row["layer"])
            target = banks.visible_target(
                joint.image(root / key / "unoccluded.png"), joint.image(root / key / "matte.png")
            )
            scores[style].append(banks.silhouette_iou(layer, target))
            if stage == "replay":
                delta[style].append(mean(legacy[key]))
            else:
                if method in (
                    "consensus",
                    "joint",
                    "routed",
                    "residual",
                    "context",
                    "shared",
                    "bidirectional",
                    "bounded",
                    "coast",
                    "cap",
                    "history",
                    "paired",
                    "lookahead",
                    "grip_residual",
                    "geometry",
                ):
                    if row["review"] != predictions[key]["review"]:
                        raise ValueError(f"Different review decision for {key}")
                    poses = predictions[key]["poses"]
                    direct = "direct_short" if method == "coast" else "direct"
                    if method in ("bidirectional", "bounded", "coast") and (
                        row["arc_applied"] or row["motion_repaired"] != (poses[method] != poses[direct])
                    ):
                        raise ValueError(f"Different {method} decision for {key}")
                    if (
                        method in ("cap", "history", "paired", "lookahead", "grip_residual", "geometry")
                        and row["arc_applied"]
                    ):
                        raise ValueError(f"Unexpected forecast for {key}")
                    if method == "routed" and row["arc_applied"] != (
                        poses["arc"] != poses["fallback_global"]
                    ):
                        raise ValueError(f"Different curve decision for {key}")
                    if method in ("residual", "context", "shared") and (
                        row["arc_applied"] != predictions[key]["arc_applied"]
                    ):
                        raise ValueError(f"Different curve decision for {key}")
                    expected = poses[result["rule"]]
                elif method == "interior":
                    if row["full_body"] != predictions[key]["gate"]:
                        raise ValueError(f"Different gate for {key}")
                    expected = predictions[key]["poses"]["fallback_global"]
                else:
                    expected = predictions[style][key][result["method"]]
                delta[style].append(float(np.abs(np.subtract(row["transform"], expected)).max()))
    summary = {k: dict(n=len(v), visible=mean(v), zero=v.count(0.0)) for k, v in scores.items()}
    for k, v in delta.items():
        if stage == "replay":
            summary[k]["legacy"] = mean(v)
        else:
            summary[k]["max_transform_difference"] = max(v)
    print(stage, summary, flush=True)
    save_json(dest / f"{subdir}.json", summary)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--interior", action="store_true")
    group.add_argument("--consensus", action="store_true")
    group.add_argument("--routed", action="store_true")
    group.add_argument("--joint", action="store_true")
    group.add_argument("--residual", action="store_true")
    group.add_argument("--context", action="store_true")
    group.add_argument("--shared", action="store_true")
    group.add_argument("--bidirectional", action="store_true")
    group.add_argument("--bounded", action="store_true")
    group.add_argument("--coast", action="store_true")
    group.add_argument("--cap", action="store_true")
    group.add_argument("--history", action="store_true")
    group.add_argument("--paired", action="store_true")
    group.add_argument("--lookahead", action="store_true")
    group.add_argument("--grip-residual", action="store_true")
    group.add_argument("--geometry", action="store_true")
    args = parser.parse_args()
    method = "selected"
    if args.grip_residual or args.geometry:
        import palm_gripgate

        output, config = palm_gripgate.OUTPUT, palm_gripgate.CONFIG
        method = "geometry" if args.geometry else "grip_residual"
    elif args.lookahead:
        import palm_lookahead

        output, config = palm_lookahead.OUTPUT, palm_lookahead.CONFIG
        method = "lookahead"
    elif args.paired:
        import train_wristpair

        output, config = train_wristpair.OUTPUT, train_wristpair.CONFIG
        method = "paired"
    elif args.history:
        import palm_history

        output, config = palm_history.OUTPUT, palm_history.CONFIG
        method = "history"
    elif args.cap:
        import measure_cap

        output, config = measure_cap.OUTPUT, measure_cap.CONFIG
        method = "cap"
    elif args.coast:
        import measure_restart

        output, config = measure_restart.OUTPUT, measure_restart.CONFIG
        method = "coast"
    elif args.bounded:
        import measure_bounded

        output, config = measure_bounded.OUTPUT, measure_bounded.CONFIG
        method = "bounded"
    elif args.bidirectional:
        import bidirectional_palm

        output, config = bidirectional_palm.OUTPUT, bidirectional_palm.CONFIG
        method = "bidirectional"
    elif args.context or args.shared:
        import palm_context

        output, config = palm_context.OUTPUT, palm_context.CONFIG
        method = "shared" if args.shared else "context"
    elif args.residual:
        import palm_residual

        output, config = palm_residual.OUTPUT, palm_residual.CONFIG
        method = "residual"
    elif args.routed or args.joint:
        import palm_consensus

        output, config = palm_consensus.ROUTING_OUTPUT, palm_consensus.ROUTING_CONFIG
        method = "routed" if args.routed else "joint"
    elif args.consensus:
        import palm_consensus

        output, config = palm_consensus.OUTPUT, palm_consensus.CONFIG
        method = "consensus"
    elif args.interior:
        import arm_data

        output, config = arm_data.OUTPUT, arm_data.CONFIG
        method = "interior"
    else:
        output, config = OUTPUT, CONFIG
    check(palm.cohort("validation"), "replay", output=output, method=method)
    cfg = joint.read(config)
    dataset = fresh(cfg, output)
    if args.coast:
        # Pass only the prefix files to the command. No continuation images are available.
        prefix = [(r, ref) for r, ref in dataset[-1] if int(r["pose"].split("-")[-1]) < cfg["prefix"]]
        dataset = (*dataset[:-1], prefix)
    check(
        dataset,
        "confirmation" if method in ("selected", "interior") else "fresh-test",
        output=output,
        method=method,
    )
