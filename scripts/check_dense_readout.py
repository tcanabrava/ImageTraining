"""Measure grip readout under an imposed crop error, independently of model selection."""

from statistics import mean

import torch

import center_features as centers
from equipment_fitter.data import save_json
from measure_centers import variant
from measure_dense_palm import trained
from measure_palm_anatomy import digest, fresh
from measure_palm_loss import poses, score
import palm_features as palm
import train_dense_palm as dense
import train_joint_grip as joint
import train_palm_loss as loss


def displacements(grips, truth):
    # [unshifted + 4 translations, design rows, xy]
    return dict(
        response_px=float((grips[1:] - grips[:1]).norm(dim=2).mean()),
        shifted_error_px=float((grips[1:] - truth).norm(dim=2).mean()),
        normal_error_px=float((grips[0] - truth).norm(dim=1).mean()),
    )


@torch.no_grad()
def probe():
    cfg = joint.read(loss.CONFIG)
    dataset = fresh(cfg, loss.OUTPUT)
    radius = joint.read(centers.CONFIG)["stress_radius"]
    shifts = centers.stress_offsets(centers.distinct(dataset), radius)
    hashes, estimates, probes = {}, {}, {}
    for seed in cfg["seeds"]:
        pack = palm.extract(dataset, seed, True, shifts, 80)
        estimates[seed], probes[seed] = {}, {}
        for name in ("pooled_original", "spatial_original", "regressed_original"):
            model = trained(name, pack, seed, hashes)
            outputs = [model(variant(pack, i), slice(None), False) for i in range(shifts.shape[1])]
            estimates[seed][name] = outputs[0]
            probes[seed][name] = torch.stack(outputs)[:, :, 0] * dataset[1]

    dest = dense.OUTPUT / "readout"
    records = poses(dataset, estimates)
    path = dest / "predictions.json"
    save_json(
        path,
        dict(
            records=records,
            hashes=hashes,
            grips={k: {m: p.tolist() for m, p in group.items()} for k, group in probes.items()},
        ),
    )
    _, report = score(dataset, records, cfg["motions"], dest, digest(path))
    original = joint.read(dense.OUTPUT / "original/comparison.json")
    for m in ("pooled_original", "spatial_original"):
        if report["overall"][m] != original["overall"][m]:
            raise ValueError("Unshifted readout result changed")
    truth = joint.labels(dataset)[:, 0] * dataset[1]
    report["radius_px"] = radius * dataset[1]
    report["response"] = {}
    for name in report["overall"]:
        stats = [displacements(group[name], truth) for group in probes.values()]
        report["response"][name] = {k: mean(s[k] for s in stats) for k in stats[0]}
    save_json(dest / "comparison.json", report)
    print(report["response"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    probe()
