"""Audit cross-fit error distributions and sensitivity to mismatched body context."""

from collections import defaultdict
from statistics import mean

import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from train_visual_selector import OUTPUT, SOURCES, Selector, decisions, digest, inputs, labels, predict
from render_selector_inputs import bank_for


def other_poses(rows, offset):
    """Cycle only among the six test poses of the same predictor/body/view/design."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        body, view, _, design = row["folder"].split("/")
        groups[row["seed"], body, view, design].append(i)
    order = [None] * len(rows)
    for indices in groups.values():
        if len({rows[i]["pose"] for i in indices}) != len(indices) or offset >= len(indices):
            raise ValueError("Expected distinct poses for the context check")
        for j, i in enumerate(indices):
            order[i] = indices[(j + offset) % len(indices)]
    return order


def summarize_errors(source):
    images, rows, bank_hash = inputs(source)
    scores = labels(source, bank_hash)
    groups = {"all": list(range(len(rows)))}
    for i, row in enumerate(rows):
        groups.setdefault(row["category"], []).append(i)
    result = {}
    for group, indices in groups.items():
        subset = scores[indices]
        result[group] = {
            "observations": len(indices),
            "central": subset[:, 1].mean().item(),
            "central_zero": int((subset[:, 1] == 0).sum()),
            "empty_central_crops": int((images[indices, 3].flatten(1).sum(1) == 0).sum()),
            "best": {name: subset[:, cols].max(1).values.mean().item() for name, cols in banks.BANKS.items()},
        }
    return result


def compare_context(source):
    images, rows, bank_hash = inputs("test")
    policy = banks.read(OUTPUT / f"{source}-policy.json")
    path = OUTPUT / f"{source}-selector.pt"
    if policy["sha256"] != digest(path):
        raise ValueError("Unmatched selector")
    net = Selector()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    net.eval()
    name = policy["bank"]
    cols = banks.BANKS[name]
    margin = policy["banks"][name]["selected"]["margin"]
    frozen = banks.read(OUTPUT / f"test-{source}-choices.json")
    if frozen["metadata"] != rows or frozen["bank_sha256"] != bank_hash:
        raise ValueError("Mismatched test frames")
    choices = []
    for offset in range(6):
        altered = images.clone()
        altered[:, :2] = images[other_poses(rows, offset), :2]
        choices.append(decisions(predict(net, altered), cols, margin))
    if choices[0].tolist() != frozen["choices"][name]:
        raise ValueError("Unable to reproduce automatic choices")
    scores = labels("test", bank_hash)[:, cols]
    values = [scores.gather(1, idx[:, None]).mean().item() for idx in choices]
    result = {
        "matched": values[0],
        "mismatched_mean": mean(values[1:]),
        "mismatched": values[1:],
        "changed_fraction": float((torch.stack(choices[1:]) != choices[0]).float().mean()),
    }
    print(source, result)
    return result


@torch.inference_mode()
def replay():
    """Export the primary decisions and verify visible IoU from the saved alpha pixels."""
    source = "held"
    choices = banks.read(OUTPUT / f"test-{source}-choices.json")
    policy = banks.read(OUTPUT / f"{source}-policy.json")
    name = policy["bank"]
    path, tasks = bank_for("test")
    if choices["bank_sha256"] != digest(path):
        raise ValueError("Placement bank changed")
    indices = {
        (r["seed"], r["folder"]): banks.BANKS[name][idx]
        for r, idx in zip(choices["metadata"], choices["choices"][name], strict=True)
    }
    expected_scores = labels("test", choices["bank_sha256"])
    selected_scores = {
        (r["seed"], r["folder"]): y[indices[r["seed"], r["folder"]]].item()
        for r, y in zip(choices["metadata"], expected_scores, strict=True)
    }
    banks.initialize()
    observed = []
    for root, size, scale, row, ref, record, _, _ in tasks:
        key = row["folder"]
        cat = row["category"]
        body = banks.cached(banks.base_path(root, row))
        art = banks.cached(root / ref["folder"] / "unoccluded.png")
        (prior,) = banks.target_guides(banks.placement, root, row, ref, size, scale, banks.CPU)
        target = banks.visible_target(
            banks.image(root / key / "unoccluded.png"), banks.image(root / key / "matte.png")
        )
        for seed, poses in record["seeds"].items():
            pose = poses[indices[int(seed), key]]
            layer = banks.affine_fit(art, ref["parts"][0], banks.guide_for(prior, pose))
            result = banks.apply_visibility(
                banks.visibility, body, layer, cat, banks.CPU, banks.thresholds[cat]["threshold"]
            )
            dest = OUTPUT / f"seed-{seed}" / key / "selected.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            result.save(dest)
            value = banks.silhouette_iou(banks.image(dest), target)
            if abs(value - selected_scores[int(seed), key]) > 1e-10:
                raise ValueError(f"Different visible IoU for {seed} {key}")
            observed.append(value)
    expected = banks.read(OUTPUT / "comparison.json")[source]["test"]["overall"][name]["visible"]
    if abs(mean(observed) - expected) > 1e-10 or len(observed) != len(indices):
        raise ValueError("Export does not match the selected placements")
    return dict(observations=len(observed), visible=mean(observed), bank=name)


if __name__ == "__main__":
    torch.set_num_threads(3)
    save_json(
        OUTPUT / "diagnostics.json",
        {
            "placements": {s: summarize_errors(s) for s in (*SOURCES, "validation", "test")},
            "body_context": {s: compare_context(s) for s in SOURCES},
            "export": replay(),
        },
    )
