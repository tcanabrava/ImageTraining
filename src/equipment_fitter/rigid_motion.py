"""Apply a reusable 2D equipment motion profile to an unchanged base atlas."""

import json
from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .data import frame, rgba, save_json


def visible_pixels(layer):
    return np.asarray(layer.getchannel("A")) >= 128


def behind_body(layer, hidden):
    alpha = np.array(layer.getchannel("A"))
    alpha[hidden] = 0
    result = layer.copy()
    result.putalpha(Image.fromarray(alpha))
    return result


def pose_layer(sprite, center, pose):
    dx, dy, angle = pose
    turned = sprite.rotate(float(angle), Image.Resampling.NEAREST, center=center)
    result = Image.new("RGBA", turned.size)
    result.paste(turned, (round(dx), round(dy)))
    return result


def render_equipment_atlas(base, reference, motion):
    if not isinstance(motion, dict) or motion.get("schema_version") != 1:
        raise ValueError("Expected rigid motion schema_version 1")
    if any(type(motion[key]) is not bool for key in ("mirror_reference", "behind_body")):
        raise ValueError("Mirror and behind-body settings must be booleans")
    frame_size = motion["frame_size"]
    if not isinstance(frame_size, (list, tuple)) or len(frame_size) != 2 or any(type(v) is not int or v <= 0 for v in frame_size):
        raise ValueError("Frame size must contain two positive integers")
    size = tuple(frame_size)
    if reference.size != size or reference.getchannel("A").getbbox() is None:
        raise ValueError("The equipment reference must be nonempty and match one frame's size")
    x, y = motion["source_grip_px"]
    if not (0 <= x < reference.width and 0 <= y < reference.height):
        raise ValueError("The source grip is outside the reference frame")
    if motion["mirror_reference"]:
        reference = ImageOps.mirror(reference)
        x = reference.width - x
    center = (x, y)
    width, height = size
    if not motion["frames"]:
        raise ValueError("No frames in motion profile")
    equipment = Image.new("RGBA", base.size)
    rectangles = []
    for index, record in enumerate(motion["frames"]):
        left, top = record["xy"]
        if (type(left) is not int or type(top) is not int or min(left, top) < 0
                or left + width > base.width or top + height > base.height):
            raise ValueError(f"Frame {index} is outside the base canvas")
        if any(left < x1 and left + width > x0 and top < y1 and top + height > y0 for x0, y0, x1, y1 in rectangles):
            raise ValueError(f"Frame {index} overlaps an earlier frame")
        rectangles.append((left, top, left + width, top + height))
        if type(record["duration_ms"]) is not int or record["duration_ms"] <= 0:
            raise ValueError(f"Frame {index} has an invalid duration")
        pose = (*record["offset_px"], record["angle_degrees"])
        if len(pose) != 3 or any(type(value) not in (int, float) or not isfinite(value) for value in pose):
            raise ValueError(f"Frame {index} has an invalid pose")
        rear = record.get("behind_body", motion["behind_body"])
        if type(rear) is not bool:
            raise ValueError(f"Frame {index} behind-body setting must be a boolean")
        layer = pose_layer(reference, center, pose)
        if rear:
            layer = behind_body(layer, visible_pixels(frame(base, motion, index, size)))
        equipment.paste(layer, (left, top))
    return equipment


def motion_layout(motion):
    return {"frame_size": motion["frame_size"],
            "frames": [{"xy": record["xy"], "duration_ms": record["duration_ms"]} for record in motion["frames"]]}


def export_rigid_motion(base_path: Path, reference_path: Path, motion_path: Path, output: Path) -> None:
    motion = json.loads(motion_path.read_text())
    inputs = {path.resolve() for path in (base_path, reference_path, motion_path)}
    for name in ("equipment.png", "layout.json"):
        dest = output / name
        if dest.resolve() in inputs or (dest.exists() and any(dest.samefile(path) for path in inputs)):
            raise ValueError("Export would overwrite an input file")
    equipment = render_equipment_atlas(rgba(base_path), rgba(reference_path), motion)
    output.mkdir(parents=True, exist_ok=True)
    equipment.save(output / "equipment.png")
    save_json(output / "layout.json", motion_layout(motion))
