"""Measure fixed-step wrist models on independent sweeps and moving arms."""

import argparse
from collections import defaultdict
from statistics import mean

import torch

from check_palm_twist import turn
from equipment_fitter.data import save_json
from measure_joint_grip import pose
from measure_palm_anatomy import digest, fresh, load, render, strongest_peak, summary
import palm_features as palm
import train_joint_grip as joint
from train_palm import Palm
import train_palm_anatomy as anatomy
from wrist_features import CONFIG, OUTPUT, recrop


def methods(cfg):
    return ["peak"] + [f"{mode}-{side}" for side in cfg["sides"] for mode in cfg["modes"]]


@torch.no_grad()
def freeze(dataset, cfg, destination):
    records = {}
    hashes = {}
    for seed in cfg["seeds"]:
        pack = palm.extract(dataset, seed, True)
        outputs = dict(peak=strongest_peak(dataset, seed, pack, hashes))
        model = Palm(pack["features"].shape[-1]).eval()
        for side in cfg["sides"]:
            data = pack if side == 40 else dict(pack, native=recrop(dataset, pack, side))
            for mode in cfg["modes"]:
                name = f"{mode}-{side}"
                state = load(OUTPUT / f"{seed}-{name}.pt", pack, seed, hashes)
                if (state["config"], state["mode"], state["side"]) != (cfg, mode, side):
                    raise ValueError("Unexpected checkpoint")
                if name == "original-40":
                    old = load(palm.OUTPUT / f"{seed}-shared-{cfg['steps']}.pt", pack, seed, hashes)
                    if any(not torch.equal(v, old["model"][k]) for k, v in state["model"].items()):
                        raise ValueError("Unmatched original training run")
                model.load_state_dict(state["model"])
                outputs[name] = model(data, slice(None), False)
        records[seed] = {
            key: {m: pose((v[i] * dataset[1]).numpy()) for m, v in outputs.items()}
            for i, key in enumerate(pack["folders"])
        }
    path = destination / "predictions.json"
    save_json(path, dict(records=records, hashes=hashes, config=cfg))
    return records, digest(path)


def angle_error(estimated, truth):
    return abs((estimated - truth + 180) % 360 - 180)


def twist_samples(dataset, records, motions):
    groups = defaultdict(list)
    for r, _ in dataset[-1]:
        a, b = motions[r["clip"]]
        if a[:3] + a[4:] == b[:3] + b[4:]:
            groups[r["body"], r["view"], r["name"], r["clip"]].append(r)
    samples = []
    for (body, view, name, motion), frames in groups.items():
        frames.sort(key=lambda r: int(r["pose"].split("-")[-1]))
        start, end = frames[0], frames[-1]
        if any(f["landmarks"][:3] != start["landmarks"][:3] for f in frames):
            raise ValueError("Unexpected arm motion")
        truth = turn(start["parts"][0]["axes"][0][:2], end["parts"][0]["axes"][0][:2])
        for seed, poses in records.items():
            first, last = poses[start["folder"]], poses[end["folder"]]
            samples.append(
                dict(
                    seed=seed,
                    body=body,
                    view=view,
                    design=name,
                    motion=motion,
                    truth=truth,
                    estimates={m: turn(first[m][2:], last[m][2:]) for m in first},
                )
            )
    return samples


def twists(dataset, records, cfg, motions, destination):
    samples = twist_samples(dataset, records, motions)
    save_json(destination / "turns.json", samples)

    def combined(rows):
        return dict(
            count=len(rows),
            truth=mean(r["truth"] for r in rows),
            methods={
                m: dict(
                    signed=mean(r["estimates"][m] for r in rows),
                    mae=mean(angle_error(r["estimates"][m], r["truth"]) for r in rows),
                )
                for m in methods(cfg)
            },
        )

    result = {"all": combined(samples)}
    for key in ["motion", "seed", "view"]:
        result[key] = {
            str(x): combined([r for r in samples if r[key] == x]) for x in sorted({r[key] for r in samples})
        }
    return result


def evaluate(cfg, replay):
    motion_cfg = joint.read(anatomy.CONFIG) if replay else cfg
    dataset = fresh(motion_cfg, anatomy.OUTPUT if replay else OUTPUT)
    destination = OUTPUT / "replay" if replay else OUTPUT
    records, sha = freeze(dataset, cfg, destination)
    print("Predictions frozen", sha, flush=True)
    rows = render(dataset, records, "fresh", destination)
    meta = {r["folder"]: r for r, _ in dataset[-1]}
    for r in rows:
        frame = meta[r["folder"]]
        r.update(motion=frame["clip"], body=frame["body"])
    save_json(destination / "frames.json", rows)
    names = methods(cfg)
    report = dict(
        config=cfg,
        prediction_sha256=sha,
        observations=len(rows),
        overall=summary(rows, names),
        turns=twists(dataset, records, cfg, motion_cfg["motions"], destination),
        cohort="anatomy-replay" if replay else "new",
    )
    for key in ("seed", "view", "body", "motion", "category"):
        report[key] = {
            str(x): summary([r for r in rows if r[key] == x], names) for x in sorted({r[key] for r in rows})
        }
    if replay:
        original = joint.read(anatomy.OUTPUT / "fresh-frames.json")
        baseline = {(r["folder"], r["seed"]): r["peak"]["visible"] for r in original}
        if len(rows) != len(baseline) or any(
            r["peak"]["visible"] != baseline[r["folder"], r["seed"]] for r in rows
        ):
            raise ValueError("Anatomy baseline changed")
    save_json(destination / "comparison.json", report)
    for m in names:
        print(m, report["overall"][m]["visible"], report["turns"]["all"]["methods"][m])


if __name__ == "__main__":
    torch.set_num_threads(3)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="store_true", help="Recheck the earlier anatomical supervision clips."
    )
    evaluate(joint.read(CONFIG), parser.parse_args().replay)
