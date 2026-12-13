"""Build publication panels from the existing LPC and Blender benchmark outputs."""

import csv
import json
from math import isclose
from pathlib import Path

from PIL import Image, ImageDraw

from equipment_fitter.data import frame, rgba, save_json
from measure_lpc_tool_swing import CONFIG, tile
from measure_mpfb_equipment_variations import silhouette_iou


OUTPUT = Path("papers/research/equipment-fitting-figures")
WALK = Path("runs/lpc-tool-motion-corrections")
TRANSFER = Path("runs/lpc-tool-body-transfer")
SWING = Path("runs/lpc-tool-swing")
MARKS = Path("runs/lpc-swing-marks")
BLENDER_REVIEW = Path("runs/mpfb-equipment-variations-576/evaluation/review")
SWORD_POSE = "start-to-mid-2"


def walk_frame(dataset, sample_id, overlay, index):
    manifest = json.loads((dataset / "dataset.json").read_text())
    sample = next(sample for sample in manifest["samples"] if sample["id"] == sample_id)
    size = tuple(manifest["frame_size"])
    clean = frame(rgba(dataset / sample["base"]), sample, index, size)
    equipment = frame(rgba(overlay), sample, index, size)
    return clean, equipment, Image.alpha_composite(clean, equipment)


def walk_panel():
    body = Path("data/lpc-rigid-tool-walk")
    hammer = WALK / "applied/two_frame_edits/hammer-west/equipment.png"
    thin_body = Path("data/lpc-tool-walk-female")
    pickaxe = TRANSFER / "applied/one_frame_shift/pickaxe-west/equipment.png"
    columns = [walk_frame(body, "hammer-west", hammer, index) for index in (1, 3, 6)]
    columns.append(walk_frame(thin_body, "pickaxe-west", pickaxe, 5))
    return tuple(zip(*columns, strict=True))


def swing_panel():
    config = json.loads(CONFIG.read_text())
    folder = SWING / "hammer-west"
    names = ("base.png", "nearest-approved-equipment.png", "target.png")
    base, baseline, target = (rgba(folder / name) for name in names)
    fitted = rgba(MARKS / "hammer-west/two_marks_with_length-equipment.png")
    order, size = config["tools"]["hammer"]["cels"], config["frame_size"]
    rows = []
    for cel in config["score_cels"]:
        clean, before, after, actual = (tile(atlas, order.index(cel), 0, size)
                                        for atlas in (base, baseline, fitted, target))
        rows.append((Image.alpha_composite(clean, before), after,
                     Image.alpha_composite(clean, after), Image.alpha_composite(clean, actual)))
    return rows


def blender_gear_panel():
    designs = (("sword", "arming-sword"), ("axe", "bearded-axe"),
               ("shield", "heater-shield"), ("armor", "plate-harness"))
    columns, examples = [], []
    for category, name in designs:
        folder = BLENDER_REVIEW / category / name
        clean, equipment, target = (rgba(folder / f"{asset}.png") for asset in ("base", "equipment", "target"))
        row = json.loads((folder / "scores.json").read_text())
        score = silhouette_iou(equipment, target)
        if not isclose(score, row["visible_iou"]["reference_bank_depth"]):
            raise ValueError(f"{name} review image does not reproduce the archived visible IoU")
        # Keep the head, hands, and all equipment while omitting the lower legs.
        layers = (equipment, Image.alpha_composite(clean, equipment), Image.alpha_composite(clean, target))
        columns.append(tuple(image.crop((0, 0, image.width, 381)) for image in layers))
        examples.append(row)
    return tuple(zip(*columns, strict=True)), examples


def blender_sword_panel():
    rows = []
    for motion in ("backhand", "overhead"):
        folder = Path(f"runs/mpfb-sword-{motion}-inbetweens-3/anchor-placement-review") / SWORD_POSE
        clean, outer, middle, target = (rgba(folder / f"{name}.png")
                                       for name in ("base", "away-from-crossing", "equipment", "target"))
        layers = (Image.alpha_composite(clean, outer), middle, Image.alpha_composite(clean, middle),
                  Image.alpha_composite(clean, target))
        rows.append(tuple(image.crop((0, 0, image.width, 49)) for image in layers))
    return rows


def panel(rows, *, zoom=4, checker_edge=4):
    # Crop all cells together to keep the same registration and scale in a panel.
    bounds = [image.getbbox() for row in rows for image in row]
    padding = max(3, checker_edge // 2)
    left = min(box[0] for box in bounds) - padding
    top = min(box[1] for box in bounds) - padding
    right = max(box[2] for box in bounds) + padding
    bottom = max(box[3] for box in bounds) + padding
    width, height = right - left, bottom - top
    gap = checker_edge // 2
    columns = len(rows[0])
    output = Image.new("RGB", (columns * width + (columns - 1) * gap,
                               len(rows) * height + (len(rows) - 1) * gap), "white")
    checker = Image.new("RGBA", (width, height), "#f5f6f7")
    draw = ImageDraw.Draw(checker)
    for y in range(0, height, checker_edge):
        for x in range(0, width, checker_edge):
            if (x + y) % (2 * checker_edge) == 0:
                draw.rectangle((x, y, x + checker_edge - 1, y + checker_edge - 1), fill="#e7ebee")
    for row_index, row in enumerate(rows):
        for column_index, image in enumerate(row):
            cell = Image.alpha_composite(checker, image.crop((left, top, right, bottom)))
            output.paste(cell, (column_index * (width + gap), row_index * (height + gap)))
    return output.resize((output.width * zoom, output.height * zoom), Image.Resampling.NEAREST)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    panel(walk_panel()).save(OUTPUT / "walk-layers.png")
    panel(swing_panel()).save(OUTPUT / "swing-corrections.png")
    gear, examples = blender_gear_panel()
    panel(gear, zoom=1, checker_edge=24).save(OUTPUT / "blender-equipment.png")
    save_json(OUTPUT / "blender-equipment-scores.json", {"samples": examples})
    panel(blender_sword_panel(), zoom=2, checker_edge=8).save(OUTPUT / "blender-keyframes.png")
    entries = {}
    figure_tools = {"tools/hammer/male/walk.png", "tools/hammer/bg.png", "tools/hammer/fg.png",
                    "tools/pickaxe/male/walk.png"}
    for directory in (WALK, TRANSFER, SWING):
        with (directory / "CREDITS.csv").open(newline="") as source:
            for entry in csv.DictReader(source):
                name = entry["filename"]
                if name.startswith(("body/", "head/")) or name in figure_tools:
                    entries[name] = {key: value.strip() for key, value in entry.items()}
    with (OUTPUT / "CREDITS.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=("filename", "notes", "authors", "licenses", "urls"),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries[name] for name in sorted(entries))


if __name__ == "__main__":
    main()
