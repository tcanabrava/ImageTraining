"""Export pinned authored Mana World layers with disjoint gear and action splits."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from equipment_fitter.data import asset_path, save_json
from equipment_fitter.rigid_motion import visible_pixels
from measure_lpc_tool_swing import pack
from measure_mana_world_chop_transfer import animation, load_sources, load_sprite


CONFIG = Path("configs/mana-world-authored-training.json")
DATASET = Path("data/mana-world-authored-training")


def pixel_hash(image):
    return sha256(image.tobytes()).hexdigest()


def source_inputs(manifest):
    parent = json.loads(Path(manifest["parent_protocol"]).read_text())
    items = [*manifest["train_items"], *manifest["validation_items"]]
    reserved = {parent["donor"], *parent["test_items"]}
    if len(set(items)) != len(items) or reserved.intersection(items):
        raise ValueError("Train, validation, and reserved equipment must be disjoint")
    if parent["same_action"] in manifest["actions"]:
        raise ValueError("The reserved chop must not appear in the training corpus")
    kept = {name: digest for name, digest in parent["sha256"].items()
            if not name.startswith(parent["weapon_folder"] + "/")}
    assets = {**kept, **manifest["sha256"]}
    gear_shapes = [assets[f'{parent["weapon_folder"]}/{item}.png'] for item in items]
    reserved_shapes = {digest for name, digest in parent["sha256"].items()
                       if name.startswith(parent["weapon_folder"] + "/") and name.endswith(".png")}
    if len(set(gear_shapes)) != len(gear_shapes) or reserved_shapes.intersection(gear_shapes):
        raise ValueError("Found duplicate artwork across the configured gear designs")
    return {**parent, "sha256": assets}


def clip(sprite, action, view, config):
    if sprite[2].find(f"./action[@name='{action}']/animation[@direction='{view}']") is None:
        return []
    return animation(sprite, action, view, config)


def export(output, config, manifest, assets):
    body = load_sprite(assets, config["body_xml"], config["body_actions"])
    reserved_body = {pixel_hash(image) for view in config["views"]
                     for _, _, image in animation(body, config["same_action"], view, config)}
    body_clips = {(action, view): animation(body, action, view, config)
                  for action in manifest["actions"] for view in manifest["views"]}
    size = config["canvas"]
    output.mkdir(parents=True, exist_ok=True)
    recorded, skipped, seen = [], Counter(), set()
    for split in ("train", "validation"):
        for item in manifest[f"{split}_items"]:
            sprite = load_sprite(assets, f'{config["weapon_folder"]}/{item}.xml')
            for view in manifest["views"]:
                reference_cels = clip(sprite, config["reference_action"], view, config)
                if not reference_cels or not visible_pixels(reference_cels[0][2]).any():
                    skipped["empty_reference_view"] += 1
                    continue
                reference_index, _, reference = reference_cels[0]
                reference_hash = pixel_hash(reference)
                for action in manifest["actions"]:
                    body_cels = body_clips[action, view]
                    target_cels = clip(sprite, action, view, config)
                    if not target_cels:
                        skipped["unsupported_clip"] += 1
                        continue
                    if [delay for _, delay, _ in body_cels] != [delay for _, delay, _ in target_cels]:
                        skipped["unmatched_timeline"] += 1
                        continue
                    rows = []
                    for phase, ((body_index, duration, clean), (target_index, _, gear)) in enumerate(
                            zip(body_cels, target_cels, strict=True)):
                        body_hash = pixel_hash(clean)
                        if body_hash in reserved_body:
                            skipped["reserved_body_duplicate"] += 1
                            continue
                        if not visible_pixels(gear).any():
                            skipped["empty_target"] += 1
                            continue
                        target_hash = pixel_hash(gear)
                        key = (body_hash, reference_hash, target_hash)
                        if key in seen:
                            skipped["duplicate_correspondence"] += 1
                            continue
                        seen.add(key)
                        rows.append({"phase": phase, "duration_ms": duration, "body_cel": body_index,
                                     "equipment_cel": target_index, "body_sha256": body_hash})
                    if not rows:
                        continue
                    folder = f"{item}/{action}-{view}"
                    dest = asset_path(output, folder)
                    dest.mkdir(parents=True, exist_ok=True)
                    reference.save(dest / "reference.png")
                    pack([body_cels[row["phase"]][2] for row in rows], size).save(dest / "base.png")
                    pack([target_cels[row["phase"]][2] for row in rows], size).save(dest / "target.png")
                    recorded.append({"item": item, "split": split, "action": action, "view": view,
                                     "folder": folder, "reference_cel": reference_index, "frames": rows})
    credits = assets["license.md"].decode()
    body_png = config["body_xml"].replace(".xml", ".png")
    source_pngs = [name for name in manifest["sha256"] if name.endswith(".png")] + [body_png]
    credit_rows = {line.split("|")[0].strip().strip("`"): line.strip() for line in credits.splitlines() if "|" in line}
    report = {"source_revision": config["revision"], "canvas": size,
              "credits": {name: credit_rows[name] for name in source_pngs},
              "excluded_action": config["same_action"], "excluded_items": [config["donor"], *config["test_items"]],
              "excluded_clean_body_hashes": sorted(reserved_body), "skipped": dict(skipped),
              "split_counts": {split: sum(len(case["frames"]) for case in recorded if case["split"] == split)
                               for split in ("train", "validation")}, "clips": recorded}
    save_json(output / "dataset.json", report)
    print(json.dumps({key: report[key] for key in ("split_counts", "skipped")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/mana-world"))
    parser.add_argument("--output", type=Path, default=DATASET)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.config.read_text())
    config = source_inputs(manifest)
    export(args.output, config, manifest, load_sources(config, args.cache, args.fetch))


if __name__ == "__main__":
    main()
