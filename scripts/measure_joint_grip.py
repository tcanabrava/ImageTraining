"""Measure selected joint hypotheses using the frozen affine and visibility models."""

from hashlib import sha256
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_attachment_shortlists import guide_for
from measure_mpfb_equipment_variations import affine_fit, silhouette_iou, visible_target
from mpfb_equipment_learning import PlacementModel, apply_visibility, build_visibility_model
from train_joint_grip import CONFIG, OUTPUT, PARENT, JointGrip, cohort, extract, infer, load_parent, read
from train_mpfb_equipment_fitting import base_path, image, target_guides
from train_mpfb_weapon_guides import BASELINE

CPU = torch.device("cpu")


def pose(points):
    grip, end = points
    return np.r_[grip, end - grip].tolist()


def freeze(settings, split, data):
    root, size, _, pairs = data
    records = {}
    hashes = {}
    for seed in settings["seeds"]:
        parent, digest = load_parent(seed)
        pack = extract(parent, data, settings)
        poses = [{"parent": pose(p)} for p in (pack["parent"] * size).numpy()]
        for mode in settings["modes"]:
            path = OUTPUT / f"seed-{seed}" / f"{mode}.pt"
            state = torch.load(path, map_location=CPU, weights_only=True)
            if (state["seed"], state["mode"], state["parent_sha256"], state["settings"]) != (
                seed,
                mode,
                digest,
                settings,
            ):
                raise ValueError(f"Unexpected checkpoint {path}")
            model = JointGrip(state["width"])
            model.load_state_dict(state["model"])
            selected, all_points, choice = infer(model, pack, mode)
            for i, rec in enumerate(poses):
                rec[mode] = pose((selected[i] * size).numpy())
                rec[mode + "_options"] = [pose(p) for p in (all_points[i] * size).numpy()]
                rec[mode + "_choice"] = int(choice[i])
            hashes[f"{seed}/{mode}"] = dict(
                step=state["step"], sha256=sha256(path.read_bytes()).hexdigest(), parent=digest
            )
        records[seed] = {row["folder"]: rec for (row, _), rec in zip(pairs, poses, strict=True)}
    path = OUTPUT / f"{split}-predictions.json"
    save_json(path, records)
    return records, hashes, sha256(path.read_bytes()).hexdigest()


def errors(pred, guide):
    grip, axis = np.array(pred).reshape(2, 2)
    truth = np.array(guide["axes"][0][:2])
    delta = grip - guide["origin"][:2]
    unit = truth / np.linalg.norm(truth)
    length = np.linalg.norm(axis)
    return dict(
        grip_px=float(np.linalg.norm(delta)),
        endpoint_px=float(np.linalg.norm(delta + axis - truth)),
        transverse_px=abs(float(delta @ [-unit[1], unit[0]])),
        length_px=abs(float(length - np.linalg.norm(truth))),
        degrees=float(np.degrees(np.arccos(np.clip(axis @ unit / max(length, 1e-8), -1, 1)))),
    )


def summarize(rows, methods):
    result = {}
    for method in methods:
        means = {k: mean(r[method][k] for r in rows) for k in rows[0][method]}
        means["zero_count"] = sum(r[method]["visible"] == 0 for r in rows)
        means["better"] = sum(r[method]["visible"] > r["parent"]["visible"] for r in rows)
        means["worse"] = sum(r[method]["visible"] < r["parent"]["visible"] for r in rows)
        result[method] = means
    return result


@torch.inference_mode()
def measure(settings, split, placement, visibility, thresholds):
    data = cohort(split, settings)
    root, size, scale, pairs = data
    predictions, hashes, bank_hash = freeze(settings, split, data)
    methods = ["parent", *settings["modes"]]
    results = []
    logged = {}
    if split == "test":
        for seed in settings["seeds"]:
            logged[seed] = {
                r["folder"]: r for r in read(PARENT / f"seed-{seed}" / "comparison.json")["frames"]
            }
    for row, ref in pairs:
        folder = root / row["folder"]
        cat = row["category"]
        body = image(base_path(root, row))
        art = image(root / ref["folder"] / "unoccluded.png")
        target = image(folder / "unoccluded.png")
        visible = visible_target(target, image(folder / "matte.png"))
        (prior,) = target_guides(placement, root, row, ref, size, scale, CPU)

        def render(p):
            layer = affine_fit(art, ref["parts"][0], guide_for(prior, p))
            result = apply_visibility(visibility, body, layer, cat, CPU, thresholds[cat]["threshold"])
            return layer, result

        for seed in settings["seeds"]:
            rec = predictions[seed][row["folder"]]
            metrics = dict(folder=row["folder"], category=cat, pose=row["pose"], view=row["view"], seed=seed)
            for method in methods:
                layer, result = render(rec[method])
                metrics[method] = dict(
                    visible=silhouette_iou(result, visible),
                    amodal=silhouette_iou(layer, target),
                    **errors(rec[method], row["parts"][0]),
                )
                if split == "test":
                    if method == "parent":
                        saved = logged[seed][row["folder"]]["learned_top_visible"]
                        if abs(metrics[method]["visible"] - saved) > 0.001:
                            raise ValueError((row["folder"], seed, saved, metrics[method]))
                    else:
                        alternatives = [metrics[method]["visible"]]
                        for index, p in enumerate(rec[method + "_options"]):
                            if index != rec[method + "_choice"]:
                                alternatives.append(silhouette_iou(render(p)[1], visible))
                        metrics[method]["best_of_three_visible"] = max(alternatives)
                    dest = OUTPUT / f"seed-{seed}" / "review" / row["folder"]
                    dest.mkdir(parents=True, exist_ok=True)
                    result.save(dest / f"{method}.png")
                    if method == "parent":
                        visible.save(dest / "target.png")
            results.append(metrics)
    save_json(OUTPUT / f"{split}-frames.json", results)
    report = dict(
        checkpoints=hashes, bank_sha256=bank_hash, frames=len(pairs), overall=summarize(results, methods)
    )
    for key in ["category", "seed", *(["pose", "view"] if split == "test" else [])]:
        report[key] = {
            str(value): summarize([r for r in results if r[key] == value], methods)
            for value in sorted({r[key] for r in results})
        }
    for cat in report["category"]:
        filtered = [r for r in results if r["category"] == cat]
        report.setdefault("category_seed", {})[cat] = {
            str(seed): summarize([r for r in filtered if r["seed"] == seed], methods)
            for seed in settings["seeds"]
        }
    save_json(OUTPUT / f"{split}-summary.json", report)
    for group, values in {"all": report["overall"], **report["category"]}.items():
        print(split, group, {k: round(v["visible"], 4) for k, v in values.items()}, flush=True)
    return report


if __name__ == "__main__":
    torch.set_num_threads(3)
    settings = read(CONFIG)
    state = torch.load(BASELINE, weights_only=True, map_location=CPU)
    placement, visibility = PlacementModel().eval(), build_visibility_model().eval()
    placement.load_state_dict(state["placement"])
    visibility.load_state_dict(state["visibility"])
    thresholds = state["report"]["visibility"]["thresholds"]
    save_json(
        OUTPUT / "comparison.json",
        {
            split: measure(settings, split, placement, visibility, thresholds)
            for split in ("validation", "test")
        },
    )
