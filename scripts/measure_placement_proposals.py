"""Freeze actual placement proposals before evaluating their target coverage."""

import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import ImageFilter

from equipment_fitter.data import rgba, save_json
from equipment_fitter.rigid_motion import visible_pixels
from measure_lpc_tool_swing import fit_silhouette, tile
from train_action_held_out_ranker import VALIDATION_ACTIONS
from train_authored_pose_ranker import CONFIG, DATASET, HOLDOUT, candidate_grid, placed_candidates, target_ious


OUTPUT = Path("runs/mana-world-placement-stages")
FAMILIES = ("local", "wide", "attachment")
WIDE_GRID = {"candidate_offsets": (-24, -12, 0, 12, 24),
             "candidate_angles": (-120, -60, -30, 0, 30, 60, 120)}


@lru_cache(maxsize=256)
def image(root, folder, name):
    return rgba(root / folder / f"{name}.png")


def frame_image(root, row, name):
    return tile(image(root, row["folder"], name), row["index"], 0, row["size"])


def attachment_points(clean, pivot):
    alpha = clean.getchannel("A")
    body = visible_pixels(clean)
    ys, xs = np.nonzero(body)
    if not len(xs):
        return np.empty((0, 2))
    inner = np.asarray(alpha.filter(ImageFilter.MinFilter(3))) >= 128
    y_coords, x_coords = np.indices(body.shape)
    height = ys.max() - ys.min()
    band = (y_coords >= ys.min() + 0.30 * height) & (y_coords <= ys.min() + 0.78 * height)
    y, x = np.nonzero(body & ~inner & band)
    points = np.column_stack((x, y))
    # Favor torso-height contour points close to the donor grip while
    # retaining alternatives on separated parts of the contour.
    distance = np.linalg.norm(points - pivot, axis=1)
    lateral = np.abs(x - np.median(xs))
    ordered = points[np.argsort(distance - 0.35 * lateral, kind="stable")]
    centers = [np.asarray(pivot)]
    for point in ordered:
        if all(np.linalg.norm(point - center) >= 9 for center in centers):
            centers.append(point)
        if len(centers) == 5:
            break
    return np.asarray(centers[1:]).reshape(-1, 2)


def proposals(clean, grip, prior, manifest):
    local = candidate_grid(manifest, prior)
    wide = candidate_grid(WIDE_GRID, prior)
    anchor_points = attachment_points(clean, np.asarray(grip) + prior[:2])
    origins = [prior[:2], *(point - grip for point in anchor_points)]
    crosses = ((0, 0), (-4, 0), (4, 0), (0, -4), (0, 4))
    around_origins = ((float(x + dx), float(y + dy), float(prior[2] + angle))
                      for (x, y), (dx, dy), angle in product(origins, crosses, WIDE_GRID["candidate_angles"]))
    distinct = dict.fromkeys([tuple(prior), *around_origins, *map(tuple, wide)])
    if len(wide) != len(local) or len(distinct) < len(local):
        raise ValueError("The study requires equal candidate budgets")
    return {"local": local.tolist(), "wide": wide.tolist(), "attachment": list(distinct)[:len(local)]}


def corpus_rows(dataset, manifest):
    source = json.loads((dataset / "dataset.json").read_text())
    grip = tuple(manifest["training_reference_grip_px"])
    tracks = defaultdict(dict)
    rows = []
    train_items = {clip["item"] for clip in source["clips"] if clip["split"] == "train"}
    elsewhere = {clip["item"] for clip in source["clips"] if clip["split"] != "train"}
    if train_items & elsewhere:
        raise ValueError("The training equipment overlaps the validation designs")
    reserved_hashes = set(source["excluded_clean_body_hashes"])
    for clip in source["clips"]:
        if clip["action"] == source["excluded_action"] or clip["item"] in source["excluded_items"]:
            raise ValueError("The reserved chop must be excluded from this corpus")
        for index, frame in enumerate(clip["frames"]):
            row = {key: clip[key] for key in ("item", "action", "view", "split", "folder")}
            row.update(index=index, cel=frame["equipment_cel"], size=source["canvas"], grip=grip,
                       body_hash=frame["body_sha256"], phase=frame["phase"])
            clean = frame_image(dataset, row, "base")
            if row["body_hash"] in reserved_hashes or sha256(clean.tobytes()).hexdigest() != row["body_hash"]:
                raise ValueError("The clean body does not match the permitted corpus manifest")
            rows.append(row)
            if row["split"] == "train":
                key = (row["action"], row["view"], row["phase"])
                reference = image(dataset, row["folder"], "reference")
                target = frame_image(dataset, row, "target")
                tracks[key][row["item"]] = fit_silhouette(
                    [("stand", reference)], target, np.ones(target.size[::-1], dtype=bool), grip)["pose"]
    action_hashes = {action: {row["body_hash"] for row in rows if row["action"] == action}
                     for action in VALIDATION_ACTIONS}
    exclusions = {action: sorted({row["action"] for row in rows if row["body_hash"] in hashes} | {action})
                  for action, hashes in action_hashes.items()}
    for row in rows:
        track = tracks[row["action"], row["view"], row["phase"]]
        donor = min((item for item in track if item != row["item"]), default=None)
        if donor is None:
            if row["split"] == "validation":
                raise ValueError(f"No independent donor for {row['folder']} cel {row['cel']}")
            continue
        prior = track[donor]
        yield {**row, "donor": donor, "excluded_actions": exclusions.get(row["action"], []),
               "candidates": proposals(frame_image(dataset, row, "base"), grip, prior, manifest)}


def chop_rows(holdout, manifest):
    for path in sorted(holdout.glob("*/same_action-motion.json")):
        folder = path.parent.name
        motion = json.loads(path.read_text())
        grip = tuple(motion["source_grip_px"])
        for index, frame in enumerate(motion["frames"]):
            row = {"folder": folder, "index": index, "size": motion["frame_size"][0], "grip": grip, "split": "test"}
            prior = [*frame["offset_px"], frame["angle_degrees"]]
            row["candidates"] = proposals(frame_image(holdout, row, "base"), grip, prior, manifest)
            yield row


def candidate_ious(root, row, family):
    ref = image(root, row["folder"], "reference")
    truth = frame_image(root, row, "target")
    return target_ious(placed_candidates(ref, tuple(row["grip"]), row["candidates"][family]), truth)


def coverage(rows, root):
    groups = defaultdict(list)
    for row in rows:
        metrics = {}
        for family in FAMILIES:
            scores = candidate_ious(root, row, family)
            metrics[family] = {"starting_iou": scores[0], "best_iou": max(scores),
                               "covered_at_50": max(scores) >= 0.5, "covered_at_70": max(scores) >= 0.7}
        groups[row.get("action", row["folder"])].append(metrics)
    return {group: {"frames": len(entries),
                    **{family: {key: mean(row[family][key] for row in entries) for key in entries[0][family]}
                       for family in FAMILIES}} for group, entries in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--score-chop", action="store_true", help="Score frozen test proposals after validation selection.")
    args = parser.parse_args()
    manifest = json.loads(args.config.read_text())
    corpus = list(corpus_rows(args.dataset, manifest))
    test = list(chop_rows(args.holdout, manifest))
    if not test:
        raise FileNotFoundError(f"No frozen chop motion profiles in {args.holdout}")
    args.output.mkdir(parents=True, exist_ok=True)
    bank = args.output / "candidate-bank.json"
    payload = {"corpus": corpus, "test": test,
               "dataset_manifest_sha256": sha256((args.dataset / "dataset.json").read_bytes()).hexdigest()}
    bank.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    validation = coverage((row for row in corpus if row["split"] == "validation"), args.dataset)
    values = {family: mean(validation[action][family]["best_iou"] for action in VALIDATION_ACTIONS)
              for family in FAMILIES}
    summary = {"candidate_bank_sha256": sha256(bank.read_bytes()).hexdigest(),
               "candidates_per_frame": len(test[0]["candidates"]["local"]),
               "validation": validation, "validation_action_mean_best_iou": values,
               "selected_family": max(FAMILIES, key=values.get)}
    save_json(args.output / "proposal-summary.json", summary)
    if args.score_chop:
        summary["reserved_chop"] = coverage(test, args.holdout)
        save_json(args.output / "proposal-summary.json", summary)
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
