"""Replay only clips where a curve forecast overrode the new pose correction."""

import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_palm_anatomy import fresh, digest
from measure_temporal_palm import clip_inputs, scale_marks, score_layers
import measure_orientation_banks as banks
from arm_fit import proposals
import palm_consensus as pc
import palm_context as ctx
import palm_residual as prior
import train_joint_grip as joint


def check():
    dest = ctx.OUTPUT / "fresh-test"
    dataset = fresh(joint.read(ctx.CONFIG), ctx.OUTPUT)
    root, size, _, pairs = dataset
    old = joint.read(dest / "predictions.json")
    records = old["records"]
    affected = {k for k, v in records.items() if v["arc_applied"]}
    policy, _, models = pc.load_policy()
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    model = ctx.load(hashes)
    output = {}
    for reference, paths, grip, axis, slices, entries in clip_inputs(dataset, dest, "studio"):
        indices = [
            i
            for sl in slices
            if any(k in affected for frame in entries[sl] for k, _ in frame)
            for i in range(sl.start, sl.stop)
        ]
        if not indices:
            continue

        def flat(path):
            return dest / "flat" / path.relative_to(root)

        paths = [flat(paths[i]) for i in indices]
        # All clips have the same phase count in this protocol.
        count = old["policy"]["config"]["phases"]
        clips = [slice(i, i + count) for i in range(0, len(indices), count)]
        candidates, _, _ = proposals(flat(reference), paths, grip, axis, clips, policy["ratio"], hashes)
        images = [joint.image(p) for p in paths]
        p, x = pc.evidence(candidates, images, axis, clips)
        blended = pc.predict(p, x, models)["joint"]
        adjusted = prior.correct(blended, ctx.predict(model, ctx.describe(blended, images, grip, axis)), size)
        base = candidates["fallback_global"]
        arc = pc.continue_arc(base, p, size, clips)
        for i, j in enumerate(indices):
            for key, part in entries[j]:
                applied = bool(np.any(arc[i] != base[i]))
                if applied != (key in affected):
                    raise ValueError("Changed forecast decision")
                if applied:
                    pose = scale_marks(
                        part, axis, grip, dict(direct=adjusted[i].tolist(), forecast=arc[i].tolist())
                    )
                    if not np.allclose(
                        pose["forecast"], records[key]["poses"]["context"], rtol=0, atol=0.001
                    ):
                        raise ValueError("Changed forecast")
                    pose["forecast"] = records[key]["poses"]["context"]
                    output[key] = pose
    if set(output) != affected or not hashes.items() <= old["policy"]["hashes"].items():
        raise ValueError("Changed inputs or incomplete predictions")
    save_json(dest / "forecast-poses.json", output)
    banks.initialize()
    rows = []
    for row, ref in pairs:
        key = row["folder"]
        if key in output:
            (result,) = score_layers((root, dest, row, ref, {"flat": output[key]}))
            rows.append(result)
    save_json(dest / "forecast-check.json", rows)
    print("Replayed", len(rows), "overrides")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
