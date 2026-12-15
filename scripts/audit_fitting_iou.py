"""Post-hoc IoU diagnostics on cached experiments. Some controls use target labels."""

import json
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image

from equipment_fitter.data import save_json
from equipment_fitter.rigid_motion import pose_layer
from measure_mana_world_chop_transfer import animation, load_sources, load_sprite
from measure_placement_proposals import frame_image
from train_authored_pose_ranker import DATASET, placed_candidates, target_ious
from measure_attachment_shortlists import guide_for, spec
from measure_lpc_tool_swing import tile, translation_scores
from measure_mpfb_equipment_variations import affine_fit, match_key, silhouette_iou, visible_target
from mpfb_equipment_learning import apply_visibility, build_visibility_model
from train_attachment_shortlists import CONFIG, TRAIN, RelativeAxisHeatmaps, CATEGORIES, body_tile, points
from train_mpfb_equipment_fitting import base_path, image, neutral_reference, read_frames, reference_banks
from train_mpfb_weapon_guides import BASELINE, TEST_ROOT

ROOT = Path("runs/blender-attachment-relative-axis")
CHOP = Path("runs/mana-world-chop-transfer")
OUTPUT = Path("runs/iou-audit")


def read(path):
    return json.loads(path.read_text())


def breakdown(rows, keys):
    groups = {}
    for row in rows:
        key = "/".join(str(row[k]) for k in keys)
        groups.setdefault(key, []).append(row)
    return {
        name: {
            k: mean(r[k] for r in group) for k, v in group[0].items() if isinstance(v, (float, np.floating))
        }
        for name, group in groups.items()
    }


def shifted(mask, dx, dy):
    # Compare in an unbounded plane, retaining all translated foreground.
    y, x = np.nonzero(mask)
    xx, yy = x + dx, y + dy
    keep = (xx >= 0) & (xx < mask.shape[1]) & (yy >= 0) & (yy < mask.shape[0])
    overlap = mask[yy[keep], xx[keep]].sum()
    return float(overlap / (2 * len(x) - overlap))


def sensitivity(target):
    mask = np.asarray(target.getchannel("A")) >= 128
    return {f"shift_{n}": mean((shifted(mask, n, 0), shifted(mask, 0, n))) for n in (1, 2, 4, 8, 16)}


def norm(v):
    return float(np.linalg.norm(v))


def interventions(prior, predicted, exact):
    """Replace subsets of grip, direction and length, keeping the legacy secondary axes."""
    g, a = np.asarray(predicted).reshape(2, 2)
    grip, axis = np.asarray(spec(exact)).reshape(2, 2)
    for i, j, k in product(range(2), repeat=3):
        name = "".join(c for c, enabled in zip("GDL", (i, j, k)) if enabled) or "direct"
        vector = axis if j else a
        length = norm(axis if k else a)
        yield name, guide_for(prior, np.r_[grip if i else g, vector * (length / norm(vector))])


@torch.inference_mode()
def blender(settings):
    checkpoint = torch.load(BASELINE, map_location="cpu", weights_only=True)
    visibility = build_visibility_model().eval()
    visibility.load_state_dict(checkpoint["visibility"])
    thresholds = checkpoint["report"]["visibility"]["thresholds"]
    _, _, rows = read_frames(TEST_ROOT, grouped=False)
    banks = reference_banks(rows)
    results = []
    for seed in settings["seeds"]:
        folder = ROOT / f"seed-{seed}"
        records = read(folder / "test-candidates.json")
        logged = {r["folder"]: r for r in read(folder / "comparison.json")["frames"]}
        for row in rows:
            key = row["folder"]
            if row["reference"] or row["name"] not in settings["test_designs"]:
                continue
            record = records[key]
            bank = banks[match_key(row)]
            neutral = neutral_reference(bank)
            original = neutral["parts"][0]
            category = row["category"]
            body = image(base_path(TEST_ROOT, row))
            target = image(TEST_ROOT / key / "unoccluded.png")
            visible = visible_target(target, image(TEST_ROOT / key / "matte.png"))
            reference = image(TEST_ROOT / neutral["folder"] / "unoccluded.png")
            exact = row["parts"][0]
            predicted = record["learned_top"]
            g, a = np.array(predicted).reshape(2, 2)
            grip, axis = np.array(spec(exact)).reshape(2, 2)
            u = axis / norm(axis)
            data = dict(
                folder=key,
                category=category,
                pose=row["pose"],
                view=row["view"],
                seed=seed,
                grip_px=norm(g - grip),
                along_px=abs(float((g - grip) @ u)),
                across_px=abs(float((g - grip) @ [-u[1], u[0]])),
                length_px=norm(a) - norm(axis),
                true_length_px=norm(axis),
                angle_deg=float(np.degrees(np.arccos(np.clip(a @ u / norm(a), -1, 1)))),
                **sensitivity(target),
            )

            def masked(layer):
                result = apply_visibility(
                    visibility, body, layer, category, torch.device("cpu"), thresholds[category]["threshold"]
                )
                return silhouette_iou(result, visible)

            for name, guide in interventions(record["prior"], predicted, exact):
                layer = affine_fit(reference, original, guide)
                data[name] = silhouette_iou(layer, target)
                if name in ("direct", "GDL"):
                    data[name + "_visible"] = masked(layer)
                    data[name + "_axis_residual_px"] = norm(
                        np.array(guide["axes"][0][:2]) - (a if name == "direct" else axis)
                    )
                if name == "direct":
                    data["direct_without_mask_vs_visible"] = silhouette_iou(layer, visible)
            data["full_basis"] = silhouette_iou(affine_fit(reference, original, exact), target)
            data["best_full_basis"] = max(
                silhouette_iou(
                    affine_fit(image(TEST_ROOT / ref["folder"] / "unoccluded.png"), ref["parts"][0], exact),
                    target,
                )
                for ref in bank
            )
            data["true_art_visible"] = masked(target)
            data["unmasked_true_art_visible"] = silhouette_iou(target, visible)
            for name, metric in (
                ("direct", "learned_top_amodal"),
                ("GDL", "exact_attachment_amodal"),
                ("direct_visible", "learned_top_visible"),
            ):
                if abs(data[name] - logged[key][metric]) > 1e-8:
                    raise ValueError((key, seed, name, data[name], logged[key][metric]))
            results.append(data)
        if (
            records.keys() != logged.keys()
            or len(logged) != 72
            or {r["folder"] for r in results if r["seed"] == seed} != logged.keys()
        ):
            raise ValueError("Unexpected case count")
    return results


def splits(settings):
    _, _, rows = read_frames(TRAIN, grouped=True)
    groups = {}
    for r in rows:
        design = r["name"].split("-", 2)[2]
        if r["reference"] or design not in settings[r["split"] + "_designs"]:
            continue
        key = r["body"] + "/" + design
        groups[key] = groups.get(key, 0) + 1
    return groups


def score_volume(reference, center, target):
    shifts = np.arange(-44, 45)
    score = translation_scores(target, np.ones(target.size[::-1], bool), shifts, shifts)
    return np.stack([score(reference.rotate(a, Image.Resampling.NEAREST, center=center)) for a in range(360)])


def maximizing_poses(volume):
    """Use signed angle, then x and y to give every tied pose a deterministic order."""
    return sorted(
        (int((a + 180) % 360 - 180), int(i - 44), int(j - 44))
        for a, j, i in np.argwhere(volume == volume.max())
    )


def donor_tracks():
    """Calibrate only against the pinned donor. Return all tied maxima."""
    config = read(Path("configs/mana-world-chop-transfer.json"))
    assets = load_sources(config, Path("data/cache/mana-world"), False)
    donor = config["donor"]
    sprite = load_sprite(assets, f'{config["weapon_folder"]}/{donor}.xml')
    tracks = {}
    for view in config["views"]:
        ref = animation(sprite, config["reference_action"], view, config)[0][2]
        grip = config["reference_grip_px"][donor][view]
        for phase, (_, _, target) in enumerate(animation(sprite, config["same_action"], view, config)):
            volume = score_volume(ref, grip, target)
            poses = maximizing_poses(volume)
            tracks[view, phase] = (np.asarray(grip), poses)
    return tracks


def mirror_shift(left, right):
    masks = [np.asarray(cel.getchannel("A")) >= 128 for cel in (left, right)]
    a, b = [np.argwhere(mask) for mask in (masks[0][:, ::-1], masks[1])]
    if a.shape != b.shape or not np.all(b - a == b[0] - a[0]):
        return None
    return (b[0] - a[0])[::-1].tolist()


def chop():
    tracks = donor_tracks()
    rows = []
    for path in sorted(CHOP.glob("*/same_action-motion.json")):
        folder = path.parent
        name, view = folder.name.rsplit("-", 1)
        motion = read(path)
        center = motion["source_grip_px"]
        reference = image(folder / "reference.png")
        truth = image(folder / "target.png")
        predicted = image(folder / "same_action-equipment.png")
        for index, frame in enumerate(motion["frames"]):
            target = tile(truth, index, 0, 160)
            prior = tile(predicted, index, 0, 160)
            x, y = map(int, frame["offset_px"])
            angle = int(frame["angle_degrees"])
            # Integer grid in an 89x89 window centered on the standing pivot.
            volume = score_volume(reference, center, target)
            pivot, poses = tracks[view, index]
            transfers = [
                silhouette_iou(pose_layer(reference, center, (*((pivot - center) + [dx, dy]), deg)), target)
                for deg, dx, dy in poses
            ]
            mirror = tile(image(CHOP / f"{name}-right" / "target.png"), index, 0, 160)

            def grid(offsets, angles):
                return float(
                    volume[
                        np.ix_(
                            (np.array(angles) + angle) % 360,
                            np.array(offsets) + y + 44,
                            np.array(offsets) + x + 44,
                        )
                    ].max()
                )

            a, j, i = np.unravel_index(volume.argmax(), volume.shape)
            data = dict(
                item=name,
                view=view,
                phase=index,
                donor=silhouette_iou(prior, target),
                donor_ties=len(poses),
                donor_dense_first=transfers[0],
                donor_dense_middle=transfers[len(poses) // 2],
                tie_range=[min(transfers), max(transfers)],
                donor_poses=poses,
                mirror_shift_xy=mirror_shift(target, mirror) if view == "left" else None,
                local=grid(range(-8, 9, 4), [-60, -30, -15, 0, 15, 30, 60]),
                fine175=grid(range(-2, 3), range(-6, 7, 2)),
                dense_xy=grid(range(-8, 9), [-60, -30, -15, 0, 15, 30, 60]),
                dense_angles=grid(range(-8, 9, 4), range(-60, 61)),
                dense_local=grid(range(-8, 9), range(-60, 61)),
                dense_full=float(volume.max()),
                dx=int(i - 44 - x),
                dy=int(j - 44 - y),
                angle_delta=int((a - angle + 180) % 360 - 180),
                **sensitivity(target),
            )
            # Check the FFT maximum against a direct nearest-neighbor render.
            rendered = pose_layer(reference, center, (int(i) - 44, int(j) - 44, int(a)))
            if abs(silhouette_iou(rendered, target) - data["dense_full"]) > 1e-10:
                raise ValueError("FFT maximum does not match direct rendering")
            if abs(grid([0], [0]) - data["donor"]) > 1e-10:
                raise ValueError("FFT score does not match the saved donor")
            rows.append(data)
    if len(rows) != 16:
        raise ValueError("Missing chop cases")
    return rows


def selector_corpus():
    rows = read(Path("runs/mana-world-placement-stages/candidate-bank.json"))["corpus"]
    train = [r for r in rows if r["split"] == "train"]
    validation = []
    clips = read(DATASET / "dataset.json")["clips"]
    lookup = {
        (c["item"], c["action"], c["view"], f["phase"]): dict(c, index=i, size=160)
        for c in clips
        for i, f in enumerate(c["frames"])
        if c["split"] == "train"
    }
    tracks = {}
    for r in rows:
        if r["split"] != "validation":
            continue
        key = (r["donor"], r["action"], r["view"], r["phase"])
        if key not in tracks:
            donor = lookup[key]
            art = image(DATASET / donor["folder"] / "reference.png")
            label = frame_image(DATASET, donor, "target")
            tracks[key] = maximizing_poses(score_volume(art, r["grip"], label))
        ties = tracks[key]
        first, middle = [(x, y, a) for a, x, y in (ties[0], ties[len(ties) // 2])]
        reference = image(DATASET / r["folder"] / "reference.png")
        target = frame_image(DATASET, r, "target")
        prior = r["candidates"]["local"][0]
        fine = [np.add(prior, d) for d in product(range(-2, 3), range(-2, 3), range(-6, 7, 2))]
        scores = [
            max(target_ious(placed_candidates(reference, r["grip"], poses), target))
            for poses in (fine, r["candidates"]["local"])
        ]
        start, low, mid = target_ious(placed_candidates(reference, r["grip"], [prior, first, middle]), target)
        validation.append(
            dict(
                action=r["action"],
                fine=scores[0],
                local=scores[1],
                donor=start,
                donor_dense_first=low,
                donor_dense_middle=mid,
                tied=float(len(ties) > 1),
            )
        )
    return dict(
        validation=breakdown(validation, ["action"]),
        unique_training_body_hashes=len({r["body_hash"] for r in train}),
        training_actions={
            k: sum(r["action"] == k for r in train) for k in sorted({r["action"] for r in train})
        },
    )


@torch.inference_mode()
def decoding():
    settings = read(CONFIG)
    results = []
    for seed in settings["seeds"]:
        state = torch.load(ROOT / f"seed-{seed}/attachment.pt", weights_only=True, map_location="cpu")
        model = RelativeAxisHeatmaps().eval()
        model.load_state_dict(state["model"])
        for root, split in [(TRAIN, "validation"), (TEST_ROOT, "test")]:
            size, _, rows = read_frames(root, root == TRAIN)
            banks = reference_banks(rows)
            for row in rows:
                if row["reference"] or row.get("split", "test") != split:
                    continue
                design = row["name"] if split == "test" else row["name"].split("-", 2)[2]
                if design not in settings[split + "_designs"]:
                    continue
                ref = neutral_reference(banks[match_key(row)])
                src = torch.tensor(points(ref["parts"][0], size), dtype=torch.float32)[None]
                body, neutral = [body_tile(base_path(root, r))[None].float() / 255 for r in [row, ref]]
                cat = torch.tensor([CATEGORIES.index(row["category"])])
                logits, pred = model.inference(body, neutral, src, cat)
                locations = model.locations.flatten(1).T
                h = logits[0, 0].flatten()
                peak = locations[h.argmax()]
                local = (locations - peak).norm(dim=1) <= 2.5 / 40
                mode = h[local].softmax(0) @ locations[local]
                gt = points(row["parts"][0], size)[0]
                results.append(
                    dict(
                        category=row["category"],
                        view=row["view"],
                        split=split,
                        seed=seed,
                        grip=norm(pred[0, 0].numpy() - gt) * 576,
                        peak=norm(peak.numpy() - gt) * 576,
                        mode=norm(mode.numpy() - gt) * 576,
                    )
                )
    return breakdown(results, ["split", "category"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    settings = read(CONFIG)
    frames = blender(settings)
    cels = chop()
    save_json(OUTPUT / "blender.json", frames)
    save_json(OUTPUT / "chop.json", cels)
    save_json(
        OUTPUT / "summary.json",
        {
            "profiles": splits(settings),
            "selector": selector_corpus(),
            "decoding_at_576": decoding(),
            "blender_view": breakdown(frames, ["category", "view"]),
            "blender": breakdown(frames, ["category"]),
            "blender_pose": breakdown(frames, ["category", "pose"]),
            "chop": breakdown(cels, ["item"]),
            "chop_phase": breakdown(cels, ["item", "phase"]),
        },
    )
