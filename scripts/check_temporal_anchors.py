"""Simulate two endpoint annotations on otherwise unobservable clips. Evaluate only interior frames."""

from collections import defaultdict
from hashlib import sha256
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_joint_grip import errors
from palm_review import alpha, encode, write_review
from measure_palm_anatomy import fresh, digest
from refine_palm import projected_guide, two_mark_source
from temporal_palm import CONFIG, OUTPUT, key_directions, fixed_position
import train_joint_grip as joint


def angle(row):
    x, y = row["parts"][0]["axes"][0][:2]
    return np.rad2deg(np.arctan2(y, x))


@torch.inference_mode()
def check():
    root, size, _, pairs = fresh(joint.read(CONFIG), OUTPUT)
    dest = OUTPUT / "confirmation"
    report = joint.read(dest / "comparison.json")
    path = dest / "predictions.json"
    if report["prediction_sha256"] != digest(path):
        raise ValueError("Changed benchmark")
    selected = report["policy"]["selected"]
    predicted = joint.read(path)["records"]["flat"]
    scores = {
        (r["folder"]): r[selected]["visible"]
        for r in joint.read(dest / "frames.json")
        if r["style"] == "flat"
    }
    groups = defaultdict(list)
    for row, ref in pairs:
        groups[ref["folder"], row["clip"]].append((row, ref))
    banks.initialize()
    review = dict(
        size=size,
        baseline="Automatic tracking",
        method="Assisted fit",
        caption="Simulated first grip and endpoint directions on identical flat inputs. Interior frames only",
        frames=[],
        masks={},
    )
    rows = []
    for group in groups.values():
        group.sort(key=lambda pair: int(pair[0]["pose"].split("-")[-1]))
        images = [joint.image(joint.base_path(dest / "flat", r)) for r, _ in group]
        if len({sha256(joint.image_channels(x).tobytes()).digest() for x in images}) != 1:
            continue
        first, ref = group[0]
        last = group[-1][0]
        art = joint.image(root / ref["folder"] / "unoccluded.png")
        source = two_mark_source(ref["parts"][0])
        base = [predicted[r["folder"]][selected] for r, _ in group]
        cases = dict(automatic=base)
        for key, offset in (("exact", 0), ("minus", -5), ("plus", 5)):
            cases[key] = key_directions(base, [angle(first) + offset, angle(last) + offset])
        point = first["parts"][0]["origin"][:2]
        cases["grip_only"] = fixed_position(base, point)
        for key in ("exact", "minus", "plus"):
            cases["fixed_" + key] = fixed_position(cases[key], point)
        for name, offset in (("left", (-3, 0)), ("right", (3, 0)), ("up", (0, -3)), ("down", (0, 3))):
            cases[name] = fixed_position(cases["exact"], np.add(point, offset))
        for i in range(1, len(group) - 1):
            row = group[i][0]
            key = row["folder"]
            cat = row["category"]
            target = banks.visible_target(
                joint.image(root / key / "unoccluded.png"), joint.image(root / key / "matte.png")
            )
            result = dict(folder=key)
            options = []
            review["masks"][key.rsplit("/", 1)[0]] = encode(alpha(images[i]) >= 128)
            review["masks"][key] = encode(alpha(target) >= 128)
            for name, poses in cases.items():
                p = poses[i]
                layer = banks.affine_fit(art, source, projected_guide(p))
                visible = banks.apply_visibility(
                    banks.visibility, images[i], layer, cat, banks.CPU, banks.thresholds[cat]["threshold"]
                )
                result[name] = dict(
                    visible=banks.silhouette_iou(visible, target),
                    **errors(p[:4], row["parts"][0]),
                )
                if name in ("automatic", "fixed_exact"):
                    options.append(dict(bits=encode(alpha(visible) >= 128), pose=p, metrics=result[name]))
            review["frames"].append(
                dict(
                    key=key,
                    seed="42+43",
                    body=row["body"],
                    view=row["view"],
                    motion=row["clip"],
                    design=cat,
                    options=options,
                )
            )
            if result["automatic"]["visible"] != scores[key]:
                raise ValueError("Control changed")
            rows.append(result)
    if not rows:
        raise ValueError("No matching ambiguous clips")
    summary = {m: {k: mean(r[m][k] for r in rows) for k in ("visible", "degrees")} for m in cases}
    print(len(rows), summary, flush=True)
    write_review(review, OUTPUT / "assisted.html")
    save_json(dest / "anchors.json", dict(summary=summary, n=len(rows), rows=rows))


if __name__ == "__main__":
    check()
