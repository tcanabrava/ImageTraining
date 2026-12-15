"""Post-hoc substitutions on frozen predictions. No updates or target-based selection."""

from hashlib import sha256
from statistics import mean

import torch

from equipment_fitter.data import save_json
from measure_attachment_shortlists import guide_for
from measure_mpfb_equipment_variations import affine_fit, silhouette_iou, visible_target
from mpfb_equipment_learning import PlacementModel, apply_visibility, build_visibility_model
from train_joint_grip import CONFIG, OUTPUT, cohort, read
from train_mpfb_equipment_fitting import base_path, image, target_guides
from train_mpfb_weapon_guides import BASELINE


@torch.inference_mode()
def measure(split):
    settings = read(CONFIG)
    root, size, scale, pairs = cohort(split, settings)
    state = torch.load(BASELINE, weights_only=True, map_location="cpu")
    visibility = build_visibility_model().eval()
    visibility.load_state_dict(state["visibility"])
    thresholds = state["report"]["visibility"]["thresholds"]
    placement = PlacementModel().eval()
    placement.load_state_dict(state["placement"])
    path = OUTPUT / f"{split}-predictions.json"
    preds = read(path)
    logged = {(str(r["seed"]), r["folder"]): r for r in read(OUTPUT / f"{split}-frames.json")}
    results = []
    for row, ref in pairs:
        key = row["folder"]
        cat = row["category"]
        body = image(base_path(root, row))
        art = image(root / ref["folder"] / "unoccluded.png")
        target = visible_target(image(root / key / "unoccluded.png"), image(root / key / "matte.png"))
        (prior,) = target_guides(placement, root, row, ref, size, scale, torch.device("cpu"))
        for seed, bank in preds.items():
            saved = logged[seed, key]
            poses = bank[key]

            def score(p):
                layer = affine_fit(art, ref["parts"][0], guide_for(prior, p))
                visible = apply_visibility(
                    visibility, body, layer, cat, torch.device("cpu"), thresholds[cat]["threshold"]
                )
                return silhouette_iou(visible, target)

            original = poses["parent"]
            joint = poses["native"]
            results.append(
                dict(
                    category=cat,
                    seed=seed,
                    folder=key,
                    original=saved["parent"]["visible"],
                    grip_only=score(joint[:2] + original[2:]),
                    axis_only=score(original[:2] + joint[2:]),
                    joint=saved["native"]["visible"],
                    first_peak=(
                        score(poses["native_options"][1])
                        if poses["native_choice"] != 1
                        else saved["native"]["visible"]
                    ),
                )
            )
    summary = {}
    for category in ["all", "sword", "axe", "shield"]:
        group = [r for r in results if category == "all" or r["category"] == category]
        summary[category] = {
            k: mean(r[k] for r in group) for k, v in group[0].items() if isinstance(v, float)
        }
    print(summary)
    save_json(
        OUTPUT / f"{split}-components.json",
        dict(bank_sha256=sha256(path.read_bytes()).hexdigest(), summary=summary, frames=results),
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    for split in ("validation", "test"):
        measure(split)
