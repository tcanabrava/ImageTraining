"""Replay a frozen within-action and cross-action transfer test on Mana World art."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
from urllib.request import urlopen
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from equipment_fitter.data import asset_path, save_json
from equipment_fitter.rigid_motion import motion_layout, render_equipment_atlas
from measure_lpc_tool_swing import fit_silhouette, pack, score_atlas, tile


CONFIG = Path("configs/mana-world-chop-transfer.json")


def load_sources(config, cache, fetch):
    assets = {}
    revision = config["revision"]
    for name, digest in config["sha256"].items():
        file = asset_path(cache / revision, name)
        if file.is_file():
            contents = file.read_bytes()
        elif fetch:
            url = f'https://raw.githubusercontent.com/{config["repository"]}/{revision}/{name}'
            with urlopen(url, timeout=30) as response:
                contents = response.read()
        else:
            raise FileNotFoundError(f"{file} is missing. Run with --fetch to retrieve the pinned source.")
        if sha256(contents).hexdigest() != digest:
            raise ValueError(f"{name} does not match the pinned checksum")
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(contents)
        assets[name] = contents
    return assets


def load_sprite(assets, appearance, actions=None):
    sprite = ElementTree.fromstring(assets[appearance])
    image = sprite.find("imageset")
    if image is None:
        raise ValueError(f"No imageset declared in {appearance}")
    source = image.attrib["src"].split("|")[0]
    with Image.open(BytesIO(assets[source])) as sheet:
        art = sheet.convert("RGBA")
    timeline = sprite if actions is None else ElementTree.fromstring(assets[actions])
    return image.attrib, art, timeline


def animation(sprite, action, view, config):
    imageset, art, timeline = sprite
    track = timeline.find(f"./action[@name='{action}']/animation[@direction='{view}']")
    if track is None:
        raise ValueError(f"Missing explicit {action} animation for {view}")
    width, height = (int(imageset[key]) for key in ("width", "height"))
    if width != height:
        raise ValueError("This benchmark requires square source cells")
    if art.width % width or art.height % height:
        raise ValueError("The sheet is not an integer grid of its declared cells")
    columns = art.width // width
    anchor_x, anchor_y = config["anchor"]
    cels = []
    for entry in track:
        if entry.tag == "end":
            break
        if entry.tag == "frame":
            indices = [int(entry.attrib["index"])]
        elif entry.tag == "sequence":
            indices = range(int(entry.attrib["start"]), int(entry.attrib["end"]) + 1)
        else:
            raise ValueError(f"Unsupported animation node {entry.tag}")
        ox, oy = (int(imageset.get(key, 0)) + int(entry.get(key, 0)) for key in ("offsetX", "offsetY"))
        for index in indices:
            cel = tile(art, index % columns, index // columns, width)
            canvas = Image.new("RGBA", (config["canvas"],) * 2)
            x, y = anchor_x - width // 2 + ox, anchor_y - height + oy
            bounds = cel.getbbox()
            if bounds and (min(x + bounds[0], y + bounds[1]) < 0
                           or max(x + bounds[2], y + bounds[3]) > config["canvas"]):
                raise ValueError(f"Clipped artwork in {action} {view} source cel {index}")
            canvas.paste(cel, (x, y))
            cels.append((index, int(entry.get("delay", 0)), canvas))
    return cels


def calibrate(reference, target_frames, grip, registration="original"):
    if registration == "plateau":
        from donor_registration import register
        return [register(reference, target, grip) for _, _, target in target_frames]
    valid = np.ones(reference.size[::-1], dtype=bool)
    return [fit_silhouette([("stand", reference)], target, valid, grip) for _, _, target in target_frames]


def profile(config, body_frames, grip, poses):
    size = config["canvas"]
    return {
        "schema_version": 1, "frame_size": [size, size], "source_grip_px": grip,
        "mirror_reference": False, "behind_body": False,
        "frames": [
            {"xy": [size * index, 0], "duration_ms": delay, "offset_px": [float(x), float(y)],
             "angle_degrees": float(angle)}
            for index, ((_, delay, _), (x, y, angle)) in enumerate(zip(body_frames, poses, strict=True))
        ],
    }


def predict(config, body_frames, view, sprite, grip, donor_grip, calibrations, output):
    size = config["canvas"]
    _, _, reference = animation(sprite, config["reference_action"], view, config)[0]
    base = pack([art for _, _, art in body_frames], size)
    if reference.getbbox() is None:
        raise ValueError(f"{view} standing equipment is empty")
    output.mkdir(parents=True, exist_ok=True)
    base.save(output / "base.png")
    reference.save(output / "reference.png")
    poses = {"static_stand": np.zeros((len(body_frames), 3))}
    for label, track in calibrations.items():
        trajectory = np.asarray([fit["pose"] for fit in track], dtype=float)
        trajectory[:, :2] += np.asarray(donor_grip) - np.asarray(grip)
        poses[label] = trajectory
    predictions = {}
    for label, track in poses.items():
        motion = profile(config, body_frames, grip, track)
        prediction = render_equipment_atlas(base, reference, motion)
        prediction.save(output / f"{label}-equipment.png")
        save_json(output / f"{label}-motion.json", motion)
        predictions[label] = prediction
    save_json(output / "layout.json", motion_layout(motion))
    return base, reference, predictions


def score_case(config, body_frames, view, sprite, grip, prepared, output):
    base, reference, predictions = prepared
    size = config["canvas"]
    target_frames = animation(sprite, config["same_action"], view, config)
    if [delay for _, delay, _ in target_frames] != [delay for _, delay, _ in body_frames]:
        raise ValueError(f"{view} target cel timings differ from the body")
    if len({index for index, _, _ in target_frames}) != len(target_frames):
        raise ValueError("The locked scoring set must not repeat source cels")
    target = pack([art for _, _, art in target_frames], size)
    target.save(output / "target.png")
    Image.alpha_composite(base, target).save(output / "target-preview.png")
    # This diagnostic is fitted only after the target-free outputs are rendered and saved.
    diagnostic = calibrate(reference, target_frames, grip)
    diagnostic_motion = profile(config, body_frames, grip, [fit["pose"] for fit in diagnostic])
    predictions["target_search"] = render_equipment_atlas(base, reference, diagnostic_motion)
    predictions["target_search"].save(output / "target_search-equipment.png")
    indices = list(range(len(target_frames)))
    truth = {index: {"visible": art} for index, (_, _, art) in enumerate(target_frames)}
    scores = {label: score_atlas(atlas, truth, indices, indices, size) for label, atlas in predictions.items()}
    if not np.allclose(list(scores["target_search"].values()), [fit["iou"] for fit in diagnostic], atol=1e-10):
        raise ValueError("Target-search scores disagree with the exported equipment atlas")
    for label in ("same_action", "other_action"):
        Image.alpha_composite(base, predictions[label]).save(output / f"{label}-preview.png")
    return {
        "body_cels": [index for index, _, _ in body_frames],
        "target_cels": [index for index, _, _ in target_frames],
        "durations_ms": [delay for _, delay, _ in body_frames],
        "visible_iou": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--cache", type=Path, default=Path("data/cache/mana-world"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--registration", choices=("original", "plateau"), default="original",
                        help="Resolve tied donor rotations on the integer grid. Target search stays fixed.")
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned inputs")
    args = parser.parse_args()
    if args.output is None:
        suffix = "-plateau" if args.registration == "plateau" else ""
        args.output = Path("runs/mana-world-chop-transfer" + suffix)
    config = json.loads(args.config.read_text())
    if config["variant"] != 0:
        raise ValueError("Only the base variant is part of this benchmark")
    assets = load_sources(config, args.cache, args.fetch)
    body = load_sprite(assets, config["body_xml"], config["body_actions"])
    donor = config["donor"]
    items = {name: load_sprite(assets, f'{config["weapon_folder"]}/{name}.xml')
             for name in (donor, *config["test_items"])}
    prepared = {}
    donor_tracks = {}
    for view in config["views"]:
        body_frames = animation(body, config["same_action"], view, config)
        _, _, donor_stand = animation(items[donor], config["reference_action"], view, config)[0]
        donor_grip = config["reference_grip_px"][donor][view]
        donor_tracks[view] = {}
        for label in ("same_action", "other_action"):
            donor_frames = animation(items[donor], config[label], view, config)
            if (len(donor_frames) != len(body_frames) or len({d for _, d, _ in donor_frames}) != 1
                    or len({d for _, d, _ in body_frames}) != 1):
                raise ValueError("The locked phase mapping requires equal-length, evenly timed clips")
            donor_tracks[view][label] = calibrate(donor_stand, donor_frames, donor_grip, args.registration)
        for name in config["test_items"]:
            grip = config["reference_grip_px"][name][view]
            output = args.output / f"{name}-{view}"
            prediction = predict(config, body_frames, view, items[name], grip, donor_grip, donor_tracks[view], output)
            prepared[name, view] = (body_frames, view, items[name], grip, prediction, output)
    results = {f"{name}-{view}": score_case(config, *case) for (name, view), case in prepared.items()}
    methods = ("static_stand", "same_action", "other_action", "target_search")
    aggregate = {method: mean(iou for row in results.values() for iou in row["visible_iou"][method].values())
                 for method in methods}
    credits = assets["license.md"].decode()
    used_pngs = [name for name in config["sha256"] if name.endswith(".png")]
    attribution = {name: next(line.strip() for line in credits.splitlines() if f"`{name}`" in line)
                   for name in used_pngs}
    summary = {"repository": config["repository"], "source_revision": config["revision"],
               "protocol": config["protocol"], "credits": attribution, "donor_calibration": donor_tracks,
               "scored_cels": sum(len(row["target_cels"]) for row in results.values()),
               "mean_iou": aggregate, "results": results}
    if args.registration != "original":
        summary["donor_registration"] = args.registration
    save_json(args.output / "summary.json", summary)
    print(json.dumps({"mean_iou": aggregate, "scored_cels": summary["scored_cels"]}, indent=2))


if __name__ == "__main__":
    main()
