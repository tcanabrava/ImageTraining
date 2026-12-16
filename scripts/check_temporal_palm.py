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


def check(dataset, stage, *, output=OUTPUT, interior=False):
    root, _, _, pairs = dataset
    dest = output / stage
    groups = defaultdict(list)
    if stage == "replay":
        saved = joint.read(previous.OUTPUT / "replay/validation/frames.json")
        legacy = defaultdict(list)
        for r in saved:
            legacy[r["folder"]].append(r["relative"]["visible"])
        for r, ref in pairs:
            if interior and r["style"] == "studio":
                continue
            groups[r["style"], ref["folder"], r["clip"]].append((r, ref))
    else:
        # Fixed subset across every camera and motion, with both designs.
        predictions = joint.read(dest / "predictions.json")["records"]
        for r, ref in pairs:
            if r["body"] == "fresh-0":
                for style in (("flat",) if interior else ("studio", "flat")):
                    groups[style, ref["folder"], r["clip"]].append((r, ref))
    scores = defaultdict(list)
    delta = defaultdict(list)
    for (style, reference, clip), frames in groups.items():
        frames.sort(key=lambda pair: int(pair[0]["pose"].split("-")[-1]))
        folder = dest / "cli" / style / reference / clip
        ref = frames[0][1]
        source = ref["parts"][0]
        body = dest / "flat" if stage == "confirmation" and style == "flat" else root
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
            method="interior" if interior else "selected",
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
                if interior:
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
    save_json(dest / "cli.json", summary)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interior", action="store_true")
    args = parser.parse_args()
    if args.interior:
        import arm_data

        output, config = arm_data.OUTPUT, arm_data.CONFIG
    else:
        output, config = OUTPUT, CONFIG
    check(palm.cohort("validation"), "replay", output=output, interior=args.interior)
    check(fresh(joint.read(config), output), "confirmation", output=output, interior=args.interior)
