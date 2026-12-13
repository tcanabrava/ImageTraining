"""Build publication panels from the existing LPC benchmark outputs."""

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

from equipment_fitter.data import frame, rgba
from measure_lpc_tool_swing import CONFIG, tile


OUTPUT = Path("papers/research/equipment-fitting-figures")
WALK = Path("runs/lpc-tool-motion-corrections")
TRANSFER = Path("runs/lpc-tool-body-transfer")
SWING = Path("runs/lpc-tool-swing")
MARKS = Path("runs/lpc-swing-marks")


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


def panel(rows):
    # Crop all cells together to keep the same registration and scale in a panel.
    bounds = [image.getbbox() for row in rows for image in row]
    left = min(box[0] for box in bounds) - 3
    top = min(box[1] for box in bounds) - 3
    right = max(box[2] for box in bounds) + 3
    bottom = max(box[3] for box in bounds) + 3
    width, height = right - left, bottom - top
    gap = 2
    columns = len(rows[0])
    output = Image.new("RGB", (columns * width + (columns - 1) * gap,
                               len(rows) * height + (len(rows) - 1) * gap), "white")
    checker = Image.new("RGBA", (width, height), "#f5f6f7")
    draw = ImageDraw.Draw(checker)
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            if (x + y) % 8 == 0:
                draw.rectangle((x, y, x + 3, y + 3), fill="#e7ebee")
    for row_index, row in enumerate(rows):
        for column_index, image in enumerate(row):
            cell = Image.alpha_composite(checker, image.crop((left, top, right, bottom)))
            output.paste(cell, (column_index * (width + gap), row_index * (height + gap)))
    return output.resize((output.width * 4, output.height * 4), Image.Resampling.NEAREST)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    panel(walk_panel()).save(OUTPUT / "walk-layers.png")
    panel(swing_panel()).save(OUTPUT / "swing-corrections.png")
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
