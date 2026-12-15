"""Compare artificial displacement training against the same fold encoders' natural errors."""

from statistics import mean

import torch

import center_features as centers
from equipment_fitter.data import save_json
from measure_joint_grip import pose
from measure_palm_anatomy import digest, fresh, load, render, summary
from measure_wrist import angle_error, twist_samples
from train_held_palm import CONFIG, OUTPUT, encoder, extract
import train_joint_grip as joint
from train_palm import Palm
import wrist_features as wrist


@torch.no_grad()
def compare(replay):
    cfg = joint.read(CONFIG)
    root = OUTPUT / "replay" if replay else OUTPUT
    protocol = joint.read(centers.CONFIG) if replay else cfg
    dataset = fresh(protocol, centers.OUTPUT if replay else OUTPUT)
    previous = joint.read(root / "comparison.json")
    if previous["config"] != cfg or digest(root / "predictions.json") != previous["prediction_sha256"]:
        raise ValueError("Changed fold experiment")
    records, hashes = {}, {}
    for fold in (0, 1):
        for seed in cfg["seeds"]:
            cell = f"{fold}-{seed}"
            pack = extract(dataset, seed, encoder(fold, seed)[0])
            state = load(OUTPUT / f"{cell}-shift.pt", pack, seed, hashes)
            if (state["mode"], state["fold"], state["config"], state["shifts"]) != (
                "shift",
                fold,
                joint.read(wrist.CONFIG),
                joint.read(centers.CONFIG),
            ) or state["stats"] != previous["training"][f"{cell}-seen.pt"]:
                raise ValueError("Unmatched shift control")
            model = Palm(pack["features"].shape[-1]).eval()
            model.load_state_dict(state["model"])
            pred = model(pack, slice(None), False) * dataset[1]
            records[cell] = {
                key: dict(shift=pose(p)) for key, p in zip(pack["folders"], pred.numpy(), strict=True)
            }
    path = root / "shift-predictions.json"
    save_json(path, dict(records=records, hashes=hashes, config=cfg))
    rows = render(dataset, records, "probe")
    base = {(r["seed"], r["folder"]): r for r in joint.read(root / "frames.json") if r["seed"] in records}
    if len(rows) != len(base):
        raise ValueError("Missing comparisons")
    for r in rows:
        r.update(base.pop((r["seed"], r["folder"])))
    save_json(root / "shift-frames.json", rows)
    turns = twist_samples(dataset, records, protocol["motions"])

    def group(part):
        return dict(observations=len(part), **summary(part, ("seen", "shift", "held")))

    report = dict(
        overall=group(rows),
        prediction_sha256=digest(path),
        comparison_sha256=previous["prediction_sha256"],
        shift_turn_mae=mean(angle_error(t["estimates"]["shift"], t["truth"]) for t in turns),
    )
    for key in ("seed", "initial_error", "motion"):
        report[key] = {k: group([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}
    print(root, report["overall"]["shift"], flush=True)
    return report


if __name__ == "__main__":
    torch.set_num_threads(3)
    save_json(OUTPUT / "shifts.json", dict(new=compare(False), replay=compare(True)))
