"""Reproduce the two development sets from saved poses and audit fresh alpha masks."""

import numpy as np
import torch

from equipment_fitter.data import save_json
import bidirectional_palm as motion
from measure_bidirectional import variants, METHODS, protocol
from measure_consensus import metrics
from measure_context import SOURCES
import measure_orientation_banks as banks
from measure_palm_anatomy import fresh
import measure_pause as pause
from measure_temporal_palm import clip_inputs, scale_marks, score_layers
import palm_context as ctx
from report_pause import load
from report_residual import audit_inputs
from train_joint_grip import image, read


def replay(study):
    dest = study.OUTPUT / "fresh-test"
    _, saved, rows = load(study.OUTPUT)
    records = saved["records"]
    # The earlier context benchmark saved direct poses only where its forecast acted.
    extras = read(dest / "forecast-poses.json") if study == ctx else {}
    dataset = fresh(read(study.CONFIG), study.OUTPUT)
    root, _, _, pairs = dataset
    updates = {}
    for _, paths, grip, axis, clips, entries in clip_inputs(dataset, dest, "studio"):
        images = [image(dest / "flat" / p.relative_to(root)) for p in paths]
        keys = [frame[0][0] for frame in entries]
        context = np.stack([records[k]["poses"]["context"] for k in keys])
        direct = np.stack(
            [
                extras[k]["direct"] if k in extras else records[k]["poses"].get("direct", context[i])
                for i, k in enumerate(keys)
            ]
        )
        options = variants(context, direct, images, clips)
        for i, frame in enumerate(entries):
            changed = {
                name: v[i].tolist() for name, v in options.items() if not np.array_equal(v[i], context[i])
            }
            if changed:
                for key, part in frame:
                    updates[key] = scale_marks(part, axis, grip, changed)
    by_key = {r["folder"]: r for r in rows}
    for r in rows:
        for m in METHODS:
            r.setdefault(m, r["context"])
    for row, ref in pairs:
        key = row["folder"]
        if key in updates:
            (result,) = score_layers((root, dest, row, ref, {"flat": updates[key]}))
            current = by_key[key]
            for m in updates[key]:
                if m in records[key]["poses"] and abs(current[m]["visible"] - result[m]["visible"]) > 1e-5:
                    raise ValueError(f"Changed replay at {key}")
                current[m] = result[m]
    return metrics(rows, METHODS)


if __name__ == "__main__":
    torch.set_num_threads(1)
    banks.initialize()
    sources = (*SOURCES, ("context", None), ("pause", None))
    result = dict(
        policy=protocol(),
        context=replay(ctx),
        pause=replay(pause),
        alpha=audit_inputs(sources, motion.OUTPUT),
    )
    save_json(motion.OUTPUT / "development.json", result)
    for k in ("context", "pause"):
        print(k, {m: (round(v["visible"] * 100, 2), v["zero"], v["below_10"]) for m, v in result[k].items()})
