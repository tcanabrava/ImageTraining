"""Measure rigid motion and pose-specific artwork on the authored LPC tool swing."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from equipment_fitter.data import save_json
from equipment_fitter.lpc import REPOSITORY, fetch_asset
from equipment_fitter.rigid_motion import behind_body, motion_layout, pose_layer, render_equipment_atlas, visible_pixels
from measure_mpfb_equipment_variations import silhouette_iou


CONFIG = Path("configs/lpc-rigid-tool-swing.json")
SEARCH_RADIUS = 44
STRETCHES = (1, 0.55, 0.7, 0.85, 1.15, 1.3, 1.5)


def load_art(config, cache, output):
    revision = config["revision"]
    credits = fetch_asset(revision, "CREDITS.csv", cache)
    catalog = {row["filename"]: row for row in csv.DictReader(io.StringIO(credits.decode("utf-8-sig")))}
    records, used = {}, []

    def image(path):
        credit = catalog[path.removeprefix("spritesheets/")]
        raw = fetch_asset(revision, path, cache)
        used.append(credit)
        records[path] = {"sha256": hashlib.sha256(raw).hexdigest(),
                         "url": f"https://raw.githubusercontent.com/{REPOSITORY}/{revision}/{path}"}
        with Image.open(io.BytesIO(raw)) as opened:
            return opened.convert("RGBA")

    body = Image.alpha_composite(*(image(path) for path in config["body_layers"]))
    tools = {name: {suffix: image(f"spritesheets/tools/{name}/{suffix}.png")
                    for suffix in ("bg", "fg", "male/walk")} for name in config["tools"]}
    save_json(output / "provenance.json", {"repository": REPOSITORY, "revision": revision, "assets": records})
    with (output / "CREDITS.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=used[0].keys())
        writer.writeheader()
        writer.writerows(used)
    return body, tools


def tile(image, column, row, edge):
    x, y = column * edge, row * edge
    if x + edge > image.width or y + edge > image.height:
        raise ValueError(f"Cel ({column}, {row}) is outside the LPC sheet")
    return image.crop((x, y, x + edge, y + edge))


def centered(image, size):
    layer = Image.new("RGBA", (size, size))
    layer.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return layer


def collect_cels(body, assets, order, row, size):
    cels = {}
    for index in dict.fromkeys(order):
        clean = centered(tile(body, index, row, 64), size)
        hidden = visible_pixels(clean)
        rear, front = (tile(assets[layer], index, row, size) for layer in ("bg", "fg"))
        visible = Image.alpha_composite(behind_body(rear, hidden), front)
        full = Image.alpha_composite(rear, front)
        # A binary ordering is unambiguous when only one authored layer is populated.
        is_rear = not bool(visible_pixels(front).any())
        cels[index] = {"body": clean, "hidden": hidden, "visible": visible, "full": full, "behind_body": is_rear}
    return cels


def translation_scores(target, valid, xs, ys):
    """Score integer shifts with linear zero-padded silhouette correlation."""
    target_mask = visible_pixels(target)
    if not target_mask.any():
        raise ValueError("An empty cel cannot calibrate a swing pose")
    shape = tuple(2 * side for side in target_mask.shape)
    window = np.ix_(ys % shape[0], xs % shape[1])
    target_frequency = np.fft.rfft2(target_mask, s=shape, axes=(0, 1))
    visible_frequency = np.fft.rfft2(valid, s=shape, axes=(0, 1))
    target_area = target_mask.sum()

    def score(rotated):
        frequency = np.fft.rfft2(visible_pixels(rotated), s=shape, axes=(0, 1)).conj()
        overlap = np.rint(np.fft.irfft2(target_frequency * frequency, s=shape, axes=(0, 1))[window])
        visible_area = np.rint(np.fft.irfft2(visible_frequency * frequency, s=shape, axes=(0, 1))[window])
        return overlap / (target_area + visible_area - overlap)

    return score


def fit_silhouette(candidates, target, valid, grip):
    offsets = np.arange(-SEARCH_RADIUS, SEARCH_RADIUS + 1)
    score = translation_scores(target, valid, offsets, offsets)

    def sweep(sprite, angles):
        best = (-1, 0, 0, 0)
        for angle in angles:
            rotated = sprite.rotate(angle, Image.Resampling.NEAREST, center=grip)
            scores = score(rotated)
            row, col = np.unravel_index(scores.argmax(), scores.shape)
            if scores[row, col] > best[0]:
                best = (float(scores[row, col]), int(offsets[col]), int(offsets[row]), angle)
        return best

    coarse = [(sweep(image, range(-180, 180, 10)), name, image) for name, image in candidates]
    best, name, image = max(coarse, key=lambda value: value[0][0])
    angle = best[3]
    score, x, y, angle = sweep(image, range(angle - 8, angle + 9, 2))
    return {"iou": score, "pose": [x, y, angle], "reference": name}


def stretch_reference(art, grip, stretch):
    inverse = 1 / stretch
    offset = grip[0] * (1 - inverse)
    return art.transform(art.size, Image.Transform.AFFINE, (inverse, 0, offset, 0, 1, 0), Image.Resampling.NEAREST)


def pack(tiles, size):
    result = Image.new("RGBA", (size * len(tiles), size))
    for index, image in enumerate(tiles):
        result.paste(image, (index * size, 0))
    return result


def interpolate_poses(order, known, query):
    anchors = sorted(known, key=order.index)
    poses = np.array([known[index]["pose"] for index in anchors], dtype=float)
    poses[:, 2] = np.rad2deg(np.unwrap(np.deg2rad(poses[:, 2])))
    return np.column_stack([np.interp([order.index(index) for index in query], [order.index(index) for index in anchors], component)
                            for component in poses.T])


def swing_profile(config, cels, order, poses):
    size = config["frame_size"]
    return {"schema_version": 1, "frame_size": [size, size], "source_grip_px": config["reference_grip_px"],
            "mirror_reference": False, "behind_body": False, "frames": [
                {"xy": [ordinal * size, 0], "duration_ms": config["frame_duration_ms"],
                 "offset_px": [float(value) for value in poses[index][:2]], "angle_degrees": float(poses[index][2]),
                 "behind_body": cels[index]["behind_body"]} for ordinal, index in enumerate(order)]}


def score_atlas(atlas, cels, order, queries, size):
    return {index: silhouette_iou(tile(atlas, order.index(index), 0, size), cels[index]["visible"]) for index in queries}


def export_pose_bank(config, order, cels, anchors, fits, bank_fits, base, reference, output):
    size = config["frame_size"]
    grip = np.array(config["reference_grip_px"])
    queries = config["score_cels"]
    art = {f"cel-{index}": cels[index]["full"] for index in anchors}
    poses = dict(zip(cels, interpolate_poses(order, {key: fits[key] for key in anchors}, cels), strict=True))
    calibrated = swing_profile(config, cels, order, poses)
    rigid = render_equipment_atlas(base, reference, calibrated)
    calibrated["pose_references"] = {f"cel-{index}": {"grip_px": (grip + fits[index]["pose"][:2]).tolist(),
                                                       "angle_degrees": fits[index]["pose"][2]} for index in anchors}
    for record, index in zip(calibrated["frames"], order, strict=True):
        approved = min(anchors, key=lambda anchor: abs(order.index(index) - order.index(anchor)))
        record["pose_reference"] = f"cel-{approved}"
    nearest = render_equipment_atlas(base, reference, calibrated, art)
    nearest.save(output / "nearest-approved-equipment.png")
    save_json(output / "nearest-approved-motion.json", calibrated)

    # This profile replays the target-guided selection from the diagnostic.
    measured = {index: bank_fits[index]["pose"] if index in bank_fits else (0, 0, 0) for index in cels}
    diagnostic = swing_profile(config, cels, order, measured)
    diagnostic["pose_references"] = {key: {"grip_px": grip.tolist(), "angle_degrees": 0} for key in art}
    for record, index in zip(diagnostic["frames"], order, strict=True):
        record["pose_reference"] = f"cel-{bank_fits[index]['reference'] if index in bank_fits else index}"
    bank = render_equipment_atlas(base, reference, diagnostic, art)
    for index, value in score_atlas(bank, cels, order, queries, size).items():
        if not np.isclose(value, bank_fits[index]["iou"]):
            raise ValueError(f"Rendered pose bank and silhouette search disagree at cel {index}")
    bank.save(output / "pose-bank-diagnostic-equipment.png")
    save_json(output / "pose-bank-diagnostic-motion.json", diagnostic)
    poses_dir = output / "poses"
    poses_dir.mkdir(exist_ok=True)
    for name, image in art.items():
        image.save(poses_dir / f"{name}.png")
    return {"own_calibrated_walk_art": score_atlas(rigid, cels, order, queries, size),
            "nearest_approved_artwork": score_atlas(nearest, cels, order, queries, size)}


def evaluate_view(config, view, body, assets, output):
    size = config["frame_size"]
    grip = tuple(config["reference_grip_px"])
    queries = config["score_cels"]
    axe_order = config["tools"]["axe"]["cels"]
    row = config["views"][view]
    results = {}
    for name in ("axe", *(item for item in config["tools"] if item != "axe")):
        tool = config["tools"][name]
        order = tool["cels"]
        cels = collect_cels(body, assets[name], order, row, size)
        reference = centered(tile(assets[name]["male/walk"], 1, 2, 64), size)
        fits = {}
        for index, cel in cels.items():
            valid = ~cel["hidden"] if cel["behind_body"] else np.ones_like(cel["hidden"])
            fits[index] = fit_silhouette([("walk", reference)], cel["visible"], valid, grip)
        if name == "axe":
            axe_fits = fits
        endpoints = {index: axe_fits[index] for index in (axe_order[0], axe_order[-1])}
        triple = {index: axe_fits[index] for index in config["tools"]["axe"]["references"]}
        candidates = {
            "one_axe_pose": interpolate_poses(axe_order, {axe_order[0]: axe_fits[axe_order[0]]}, cels),
            "two_axe_poses": interpolate_poses(axe_order, endpoints, cels),
            "three_axe_poses": interpolate_poses(axe_order, triple, cels),
            "dense_axe_motion": interpolate_poses(axe_order, axe_fits, cels),
            "target_fitted_rigid": interpolate_poses(order, fits, cels),
        }
        base = pack([cels[index]["body"] for index in order], size)
        dest = output / f"{name}-{view}"
        dest.mkdir(parents=True, exist_ok=True)
        base.save(dest / "base.png")
        pack([cels[index]["visible"] for index in order], size).save(dest / "target.png")
        reference.save(dest / "reference.png")
        results[name] = {}
        for method, poses in candidates.items():
            if method == "dense_axe_motion" and name == "axe":
                continue
            by_cel = dict(zip(cels, poses, strict=True))
            profile = swing_profile(config, cels, order, by_cel)
            predicted = render_equipment_atlas(base, reference, profile)
            if method == "target_fitted_rigid":
                predicted.save(dest / "rigid-grid-equipment.png")
                for index in cels:
                    scored = silhouette_iou(tile(predicted, order.index(index), 0, size), cels[index]["visible"])
                    if not np.isclose(scored, fits[index]["iou"]):
                        raise ValueError(f"Correlation and rendered silhouette disagree for {name} {view} cel {index}")
                continue
            if method == "three_axe_poses":
                predicted.save(dest / "equipment.png")
                save_json(dest / "motion.json", profile)
                save_json(dest / "layout.json", motion_layout(profile))
            results[name][method] = score_atlas(predicted, cels, order, queries, size)
        results[name]["rigid_grid_search"] = fits
        results[name]["layer_order"] = {
            "front_entire_clip": {index: silhouette_iou(cel["full"], cel["visible"]) for index, cel in cels.items()},
            "behind_entire_clip": {index: silhouette_iou(behind_body(cel["full"], cel["hidden"]), cel["visible"])
                                   for index, cel in cels.items()},
            "authored_frame_order": {index: silhouette_iou(behind_body(cel["full"], cel["hidden"])
                                                              if cel["behind_body"] else cel["full"], cel["visible"])
                                     for index, cel in cels.items()},
        }
        bank = [(index, cels[index]["full"]) for index in tool["references"]]
        variants = [(stretch, stretch_reference(reference, grip, stretch)) for stretch in STRETCHES[1:]]
        results[name]["reference_bank_grid_search"] = {}
        results[name]["longitudinal_grid_search"] = {}
        for index in queries:
            cel = cels[index]
            valid = ~cel["hidden"] if cel["behind_body"] else np.ones_like(cel["hidden"])
            results[name]["reference_bank_grid_search"][index] = fit_silhouette(bank, cel["visible"], valid, grip)
            stretched = fit_silhouette(variants, cel["visible"], valid, grip)
            results[name]["longitudinal_grid_search"][index] = max((stretched, fits[index]), key=lambda fit: fit["iou"])
        results[name].update(export_pose_bank(config, order, cels, tool["references"], fits,
                                              results[name]["reference_bank_grid_search"], base, reference, dest))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/lpc"))
    parser.add_argument("--output", type=Path, default=Path("runs/lpc-tool-swing"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    body, assets = load_art(config, args.cache, args.output)
    results = {view: evaluate_view(config, view, body, assets, args.output) for view in config["views"]}
    score_cels = config["score_cels"]
    means = {view: {name: {method: mean(scores[index]["iou"] if isinstance(scores[index], dict) else scores[index]
                                      for index in score_cels) for method, scores in methods.items() if method != "layer_order"}
                    for name, methods in view_results.items()} for view, view_results in results.items()}
    layers = {view: {name: {method: mean(scores.values()) for method, scores in methods["layer_order"].items()}
                     for name, methods in view_results.items()} for view, view_results in results.items()}
    save_json(args.output / "summary.json", {"selection": config, "translation_search_radius_px": SEARCH_RADIUS,
                                            "longitudinal_stretches": STRETCHES, "means": means,
                                            "layer_order_means": layers, "results": results})
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
