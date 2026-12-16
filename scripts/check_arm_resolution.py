"""Replay confirmation with less input detail, keeping the final rendering and targets fixed."""

from multiprocessing import get_context

import numpy as np
from PIL import Image
import torch

from equipment_fitter.data import save_json
from arm_data import CONFIG, OUTPUT
from arm_fit import proposals
import measure_orientation_banks as banks
from measure_palm_anatomy import fresh, digest, summary
from measure_temporal_palm import clip_inputs, scale_marks, score_layers
from report_temporal_palm import compare
import train_joint_grip as joint

SIDE = 384


def reduce_input(source, root):
    image = joint.image(source)
    target = OUTPUT / "resolution" / source.relative_to(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    mask = image.getchannel("A").resize((SIDE, SIDE), Image.Resampling.LANCZOS)
    body = Image.new("RGBA", mask.size, (153, 153, 153, 255))
    body.putalpha(mask)
    body.save(target)
    return target


def check():
    dest = OUTPUT / "confirmation"
    report = joint.read(dest / "comparison.json")
    policy = report["policy"]
    if policy["selected"] != "fallback_global" or policy != joint.read(OUTPUT / "selection.json"):
        raise ValueError("Unexpected policy")
    dataset = fresh(joint.read(CONFIG), OUTPUT)
    root, size, _, pairs = dataset
    scale = SIDE / size
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    records = {}
    for source, paths, grip, axis, slices, entries in clip_inputs(dataset, dest, "studio"):
        images = [reduce_input(p, root) for p in paths]
        estimates, _, gate = proposals(
            reduce_input(source, root),
            images,
            np.multiply(grip, scale),
            axis * scale,
            slices,
            policy["ratio"],
            hashes,
        )
        for i, frame in enumerate(entries):
            low = dict(track=estimates["track"][i], fallback_global=estimates["fallback_global"][i])
            # Width and shear are relative to the nominal 10 px basis in both projections.
            shared = {k: [*(np.array(p[:4]) / scale).tolist(), *p[4:]] for k, p in low.items()}
            for folder, part in frame:
                records[folder] = dict(poses=scale_marks(part, axis, grip, shared), gate=bool(gate[i]))
    if hashes != policy["hashes"] or len(records) != len(pairs):
        raise ValueError("Changed weights or missing inputs")
    path = OUTPUT / "resolution/predictions.json"
    save_json(path, dict(records=records, policy=policy, size=SIDE))
    tasks = [(root, dest, r, ref, {"flat": records[r["folder"]]["poses"]}) for r, ref in pairs]
    with get_context("spawn").Pool(6, initializer=banks.initialize) as pool:
        rows = [batch[0] for batch in pool.imap(score_layers, tasks, chunksize=4)]
    full = joint.read(dest / "predictions.json")
    if report["prediction_sha256"] != digest(dest / "predictions.json"):
        raise ValueError("Changed full resolution predictions")
    changed = sum(record["gate"] != full["records"][k]["gate"] for k, record in records.items())
    methods = ("track", "fallback_global")
    result = dict(
        input_size=SIDE,
        output_size=size,
        prediction_sha256=digest(path),
        native_sha256=report["prediction_sha256"],
        gate_changed_layers=changed,
        overall=summary(rows, methods),
        paired=compare(rows, *methods),
        views={v: summary([r for r in rows if r["view"] == v], methods) for v in policy["config"]["views"]},
    )
    save_json(path.parent / "frames.json", rows)
    save_json(path.parent / "comparison.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    check()
