"""Choose checkpoints on rendered validation overlap and replay the fixed regression cases."""

from hashlib import sha256
from multiprocessing import get_context
from statistics import mean

import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_joint_grip import errors, pose
from train_palm import Palm, read_pack
from palm_features import CONFIG, OUTPUT, cohort
import train_joint_grip as joint


@torch.inference_mode()
def freeze(split, cfg, selected):
    _, size, _, pairs = cohort(split)
    folders = [r["folder"] for r, _ in pairs]
    records = {}
    hashes = {}
    for seed in cfg["seeds"]:
        records[seed] = {key: {} for key in folders}
        for mode in cfg["modes"]:
            data = read_pack(split, seed, mode != "item", folders, cfg)
            model = Palm(data["features"].shape[-1]).eval()
            steps = cfg["checkpoints"] if selected is None else [selected[seed][mode]]
            for step in steps:
                path = OUTPUT / f"{seed}-{mode}-{step}.pt"
                state = torch.load(path, map_location="cpu", weights_only=True)
                if (state["seed"], state["mode"], state["step"], state["config"], state["parent_sha256"]) != (
                    seed,
                    mode,
                    step,
                    cfg,
                    data["parent_sha256"],
                ):
                    raise ValueError(f"Stale checkpoint {path}")
                model.load_state_dict(state["model"])
                hashes[path.name] = sha256(path.read_bytes()).hexdigest()
                pred = model(data, slice(None), mode in ("polar", "mask"))
                name = f"{mode}-{step}" if selected is None else mode
                for key, points in zip(folders, (pred * size).numpy(), strict=True):
                    records[seed][key][name] = pose(points)
    path = OUTPUT / f"{split}-predictions.json"
    save_json(path, dict(records=records, hashes=hashes, config=cfg))
    return records, sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def score(task, export=None):
    split, root, size, scale, row, ref, options = task
    key = row["folder"]
    cat = row["category"]
    body = banks.cached(banks.base_path(root, row))
    art = banks.cached(root / ref["folder"] / "unoccluded.png")
    full = banks.image(root / key / "unoccluded.png")
    target = banks.visible_target(full, banks.image(root / key / "matte.png"))
    (prior,) = banks.target_guides(banks.placement, root, row, ref, size, scale, banks.CPU)
    results = []
    for seed, poses in options.items():
        rec = dict(folder=key, seed=seed, category=cat, pose=row["pose"], view=row["view"])
        for name, p in poses.items():
            layer = banks.affine_fit(art, ref["parts"][0], banks.guide_for(prior, p))
            visible = banks.apply_visibility(
                banks.visibility, body, layer, cat, banks.CPU, banks.thresholds[cat]["threshold"]
            )
            if split == "test" or export is not None:
                path = (export or OUTPUT) / f"seed-{seed}" / key / f"{name}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                visible.save(path)
                visible = banks.image(path)
            rec[name] = dict(
                visible=banks.silhouette_iou(visible, target),
                amodal=banks.silhouette_iou(layer, full),
                **errors(p, row["parts"][0]),
            )
        results.append(rec)
    return results


def evaluate(split, cfg, selected=None):
    predictions, digest = freeze(split, cfg, selected)
    root, size, scale, pairs = joint.cohort(split, joint.read(joint.CONFIG))
    baseline = joint.read(joint.OUTPUT / f"{split}-predictions.json")
    logged = {
        (r["seed"], r["folder"]): r["first_peak"]
        for r in joint.read(joint.OUTPUT / f"{split}-components.json")["frames"]
    }
    tasks = []
    for row, ref in pairs:
        key = row["folder"]
        options = {
            seed: dict(peak=baseline[str(seed)][key]["native_options"][1], **predictions[seed].get(key, {}))
            for seed in cfg["seeds"]
        }
        tasks.append((split, root, size, scale, row, ref, options))
    with get_context("spawn").Pool(5, initializer=banks.initialize) as pool:
        rows = [r for batch in pool.imap(score, tasks) for r in batch]
    for r in rows:
        if abs(logged[str(r["seed"]), r["folder"]] - r["peak"]["visible"]) > 1e-10:
            raise ValueError("Frozen baseline changed")
    palms = [r for r in rows if r["category"] != "shield"]
    if split == "validation":
        trials = {
            seed: {
                mode: {
                    step: mean(r[f"{mode}-{step}"]["visible"] for r in palms if r["seed"] == seed)
                    for step in cfg["checkpoints"]
                }
                for mode in cfg["modes"]
            }
            for seed in cfg["seeds"]
        }
        selected = {
            seed: {mode: max(scores, key=scores.get) for mode, scores in modes.items()}
            for seed, modes in trials.items()
        }
        save_json(OUTPUT / "selection.json", dict(selected=selected, trials=trials))
        print(trials, flush=True)
    for r in rows:
        for mode in cfg["modes"]:
            if r["category"] == "shield":
                r[mode] = r["peak"]
            elif split == "validation":
                r[mode] = r[f"{mode}-{selected[r['seed']][mode]}"]
    save_json(OUTPUT / f"{split}-frames.json", rows)

    def summary(group):
        result = {}
        for m in ["peak", *cfg["modes"]]:
            result[m] = {k: mean(r[m][k] for r in group) for k in group[0]["peak"]}
            result[m]["zero"] = sum(r[m]["visible"] == 0 for r in group)
            result[m]["wins"] = sum(r[m]["visible"] > r["peak"]["visible"] for r in group)
        return result

    report = dict(
        prediction_sha256=digest, observations=len(rows), overall=summary(rows), palms=summary(palms)
    )
    for k in ["category", "seed"] + (["pose", "view"] if split == "test" else []):
        report[k] = {str(v): summary([r for r in palms if r[k] == v]) for v in sorted({r[k] for r in palms})}
    for group in ["overall", "palms"]:
        print(split, group, {m: round(v["visible"], 5) for m, v in report[group].items()}, flush=True)
    return report, selected


if __name__ == "__main__":
    torch.set_num_threads(3)
    cfg = joint.read(CONFIG)
    valid, chosen = evaluate("validation", cfg)
    test, _ = evaluate("test", cfg, chosen)
    save_json(
        OUTPUT / "comparison.json",
        dict(config=cfg, selection=joint.read(OUTPUT / "selection.json"), validation=valid, test=test),
    )
