"""Compare equipment-only layer fits against Blender silhouette and visibility targets."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path("runs/mpfb-equipment-variations-576")
METHODS = ("translation", "neutral_projection", "reference_bank", "reference_bank_depth")
REVIEW_CASE = ("lean", "quarter", "cross-body")


def match_key(row):
    return row["body"], row["view"], row["name"]


def alpha(image):
    return np.asarray(image.getchannel("A"))


def silhouette_iou(first, second):
    a, b = alpha(first) >= 128, alpha(second) >= 128
    intersection, union = (a & b).sum(), (a | b).sum()
    return float(intersection / union) if union else 1.0


def visible_target(art, matte):
    # Workbench writes the flat black/white matte as sRGB. At an antialiased
    # boundary its brightness represents the gear's share of the covered sample.
    rgb = np.asarray(matte.getchannel("R"), dtype=np.float32) / 255
    coverage = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    visible = np.minimum(alpha(art), np.rint(coverage * alpha(matte))).astype(np.uint8)
    result = art.copy()
    result.putalpha(Image.fromarray(visible))
    return result


def project_basis(part):
    axes = np.array(part["axes"])[:, :2]
    primary = axes[0]
    length = np.linalg.norm(primary)
    if length > 0.001:
        direction = primary / length
    else:
        cross = axes[1]
        direction = np.array([cross[1], -cross[0]]) / np.linalg.norm(cross)
    side = np.array([-direction[1], direction[0]])
    cross = float(axes[1] @ side)
    depth = float(axes[2] @ side)
    # A minimum thickness makes a nearly edge-on sprite transform invertible.
    width = np.hypot(cross, depth)
    width = np.copysign(max(width, 0.5), cross)
    return np.column_stack((direction * max(length, 0.5), direction * (axes[1] @ direction) + side * width))


def affine_fit(image, original, target, translate=False):
    matrix = np.identity(2) if translate else project_basis(original) @ np.linalg.inv(project_basis(target))
    offset = np.array(original["origin"][:2]) - matrix @ target["origin"][:2]
    affine = np.column_stack((matrix, offset)).ravel()
    return image.transform(image.size, Image.Transform.AFFINE, affine, Image.Resampling.BICUBIC)


def unit_orientation(guide, pixels_per_unit):
    axes = np.array(guide["axes"])
    axes[:, 2] *= pixels_per_unit
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


def select_reference(references, target, pixels_per_unit):
    orientation = [unit_orientation(part, pixels_per_unit) for part in target["parts"]]

    def distance(candidate):
        return sum(np.square(unit_orientation(part, pixels_per_unit) - desired).mean()
                   for part, desired in zip(candidate["parts"], orientation, strict=True))

    return min(references, key=distance)


def trim_to_body(image, part, depth):
    box = image.getchannel("A").getbbox()
    if box is None:
        return image
    x0, y0, x1, y1 = box
    origin = np.array(part["origin"])
    axes = np.array(part["axes"])
    # The first two axes define the equipment plane. Reserve space for its
    # near surface and bound the extrapolation where that plane is edge-on.
    transform = axes[:2, :2]
    if np.linalg.cond(transform) < 20:
        slope = np.linalg.solve(transform, axes[:2, 2])
    else:
        slope = np.zeros(2)
    y, x = np.ogrid[y0:y1, x0:x1]
    delta = (x + 0.5 - origin[0]) * slope[0] + (y + 0.5 - origin[1]) * slope[1]
    bounds = np.abs(axes[:2, 2]).sum()
    near_surface = origin[2] + np.clip(delta, -bounds, bounds) - abs(axes[2, 2]) - 0.012
    hidden = depth[y0:y1, x0:x1] < near_surface
    channel = alpha(image).copy()
    channel[y0:y1, x0:x1][hidden] = 0
    result = image.copy()
    result.putalpha(Image.fromarray(channel))
    return result


def composite_parts(parts, size):
    result = Image.new("RGBA", size)
    for guide, image in sorted(parts, key=lambda pair: pair[0]["origin"][2], reverse=True):
        result.alpha_composite(image)
    return result


def fit_parts(reference, target, root):
    folder = root / reference["folder"]
    parts = reference["parts"]
    images = [Image.open(folder / ("unoccluded.png" if len(parts) == 1 else f"part-{index}.png")).convert("RGBA")
              for index in range(len(parts))]
    return [(dest, affine_fit(image, source, dest))
            for image, source, dest in zip(images, parts, target["parts"], strict=True)]


def report_stats(rows):
    return {"frames": len(rows),
            **{name: round(float(np.mean([row["visible_iou"][name] for row in rows])), 6) for name in METHODS},
            "at_least_90": {name: sum(row["visible_iou"][name] >= 0.90 for row in rows) for name in METHODS},
            "unoccluded_bank_projection": round(float(np.mean([row["unoccluded_bank_iou"] for row in rows])), 6)}


def export_test(output, source, target, prediction, score):
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, output / "base.png")
    target.save(output / "target.png")
    prediction.save(output / "equipment.png")
    (output / "scores.json").write_text(json.dumps(score, indent=2) + "\n")


def collection_sheet(root, review, categories):
    tile_width, tile_height = 276, 250
    columns = max(len(items) for items in categories.values())
    sheet = Image.new("RGB", (tile_width * columns, tile_height * len(categories)), "#24303c")
    painter = ImageDraw.Draw(sheet)
    for row, (category, items) in enumerate(categories.items()):
        view_pose = ("front", "cross-body") if category in {"sword", "axe"} else ("quarter", "neutral")
        for column, item in enumerate(items):
            image = Image.open(root.joinpath("lean", *view_pose, item["name"], "unoccluded.png")).convert("RGBA")
            image = image.crop(image.getchannel("A").getbbox())
            image.thumbnail((tile_width - 20, tile_height - 40), Image.Resampling.LANCZOS)
            x, y = column * tile_width, row * tile_height
            painter.text((x + 14, y + 8), item["name"], fill="white", font_size=16)
            sheet.paste(image, (x + (tile_width - image.width) // 2, y + 30 + (tile_height - 30 - image.height) // 2),
                        image.getchannel("A"))
    sheet.save(review / "collection.png")


def review_sheets(root, output, rows, size):
    categories = defaultdict(list)
    # This score-independent pose is shared by all shapes in the contact sheets.
    for row in rows:
        if (row["body"], row["view"], row["pose"]) == REVIEW_CASE:
            categories[row["category"]].append(row)
    if not categories:
        return
    review = output / "review"
    for category, items in categories.items():
        sheet = Image.new("RGB", (size * 2, (size + 36) * len(items) + 32), "#24303c")
        painter = ImageDraw.Draw(sheet)
        painter.text((14, 8), "Fitted layer over original base", fill="white", font_size=16)
        painter.text((size + 14, 8), "Blender target over original base", fill="white", font_size=16)
        for index, item in enumerate(items):
            folder = output / "layers" / item["folder"]
            bundle = review / category / item["name"]
            shutil.copytree(folder, bundle, dirs_exist_ok=True)
            base = Image.open(folder / "base.png").convert("RGBA")
            y = 32 + index * (size + 36)
            score = item["visible_iou"]["reference_bank_depth"]
            painter.text((14, y + 8), f"{item['name']}  ·  {score:.1%} IoU", fill="white", font_size=16)
            for col, filename in enumerate(("equipment.png", "target.png")):
                overlay = Image.open(folder / filename).convert("RGBA")
                composite = Image.new("RGBA", base.size, "#3a4855")
                composite.alpha_composite(base)
                composite.alpha_composite(overlay)
                sheet.paste(composite.convert("RGB"), (col * size, y + 36))
        sheet.save(review / f"{category}.png")
    collection_sheet(root, review, categories)
    (review / "README.txt").write_text(
        "Each example uses the same body, camera and test pose.\n"
        f"Open base.png and add equipment.png as a new layer at its original {size} × {size} dimensions.\n"
        "To compare with the renderer, toggle target.png in place of equipment.png.\n"
        "The first column of each contact sheet is the fitting method using reference views and body depth.\n"
    )
    shutil.make_archive(str(output / "equipment-review"), "zip", review)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renders", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.renders
    output = args.output or root / "evaluation"
    dataset = json.loads((root / "frames.json").read_text())
    size = dataset["size"]
    pixels_per_unit = size / dataset["ortho_scale"]
    rows = dataset["frames"]
    references = defaultdict(list)
    for row in rows:
        if row["reference"]:
            references[match_key(row)].append(row)
    scored = []
    seen_depth_path, depth = None, None
    for row in rows:
        if row["reference"]:
            continue
        folder = root / row["folder"]
        base = folder.parent / "base.png"
        depth_path = folder.parent / "body-depth.npy"
        if depth_path != seen_depth_path:
            depth = np.load(depth_path)
            seen_depth_path = depth_path
        art = Image.open(folder / "unoccluded.png").convert("RGBA")
        matte = Image.open(folder / "matte.png").convert("RGBA")
        target = visible_target(art, matte)
        bounds = art.getchannel("A").getbbox()
        if bounds is None or min(bounds[0], bounds[1], size - bounds[2], size - bounds[3]) == 0:
            raise ValueError(f"Equipment is empty or clipped in {folder}.")
        bank = references[match_key(row)]
        neutral = next(ref for ref in bank if ref["pose"] == "neutral")
        reference = select_reference(bank, row, pixels_per_unit)
        neutral_art = Image.open(root / neutral["folder"] / "unoccluded.png").convert("RGBA")
        translated = affine_fit(neutral_art, neutral["parts"][0], row["parts"][0], translate=True)
        neutral_fit = composite_parts(fit_parts(neutral, row, root), art.size)
        projections = fit_parts(reference, row, root)
        bank_fit = composite_parts(projections, art.size)
        kept_parts = [(part, trim_to_body(layer, part, depth)) for part, layer in projections]
        prediction = composite_parts(kept_parts, art.size)
        visible = dict(zip(METHODS, (translated, neutral_fit, bank_fit, prediction)))
        score = {**{key: row[key] for key in ("name", "category", "body", "view", "pose", "folder")},
                 "selected_reference": reference["pose"],
                 "target_pixels": int((alpha(target) >= 128).sum()),
                 "unoccluded_pixels": int((alpha(art) >= 128).sum()),
                 "unoccluded_bank_iou": silhouette_iou(bank_fit, art),
                 "visible_iou": {name: silhouette_iou(layer, target) for name, layer in visible.items()}}
        export_test(output / "layers" / row["folder"], base, target, prediction, score)
        scored.append(score)

    by_category, by_design, by_pose = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in scored:
        by_category[row["category"]].append(row)
        by_design[row["name"]].append(row)
        by_pose[row["pose"]].append(row)
    summary = {"method": "Rig-projected 2D references and an approximate posed-body depth mask.",
               "metric": "Mean per-frame visible alpha IoU at alpha >= 128.",
               "canvas": size, "references_per_design_body_and_view": sorted({len(bank) for bank in references.values()}),
               "overall": report_stats(scored),
               "by_category": {key: report_stats(group) for key, group in by_category.items()},
               "by_design": {key: {"category": group[0]["category"], **report_stats(group)}
                             for key, group in by_design.items()},
               "by_pose": {key: report_stats(group) for key, group in by_pose.items()}}
    (output / "frames.json").write_text(json.dumps(scored, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    review_sheets(root, output, scored, size)
    print(json.dumps({"overall": summary["overall"], "by_category": summary["by_category"]}, indent=2))


if __name__ == "__main__":
    main()
