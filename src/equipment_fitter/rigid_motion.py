"""Apply a reusable 2D equipment motion profile to an unchanged base atlas."""

import json
from math import atan2, cos, degrees, hypot, isfinite, radians, sin
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps

from .data import frame, rgba, save_json


def valid_pose_reference_name(name):
    return isinstance(name, str) and name != "default" and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", name) is not None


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


def stretched_pose_layer(sprite, center, pose, scale, axis):
    dx, dy, angle = pose
    c, s = cos(radians(angle)), sin(radians(angle))
    direction = np.array([cos(radians(axis)), sin(radians(axis))])
    inverse_stretch = np.eye(2) + (1 / scale - 1) * np.outer(direction, direction)
    inverse = inverse_stretch @ np.array([[c, -s], [s, c]])
    center = np.asarray(center)
    offset = center - inverse @ (center + [dx, dy])
    transform = np.column_stack((inverse, offset)).ravel()
    return sprite.transform(sprite.size, Image.Transform.AFFINE, transform, Image.Resampling.NEAREST)


def reference_center(image, size, grip):
    if image.size != size or image.getchannel("A").getbbox() is None:
        raise ValueError("Every equipment reference must be nonempty and match one frame's size")
    if (not isinstance(grip, (tuple, list)) or len(grip) != 2 or
            any(type(value) not in (int, float) or not 0 <= value < limit for value, limit in zip(grip, size))):
        raise ValueError("A source grip is outside the reference frame")
    return tuple(grip)


def fit_motion_marks(motion, record, source_marks, target_marks, *, match_length=False):
    """Use two corresponding image points to reposition and rotate the selected artwork."""
    width, height = motion["frame_size"]
    size = (width, height)
    for pair in (source_marks, target_marks):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(
            not isinstance(point, (list, tuple)) or len(point) != 2 or any(
                type(value) not in (int, float) or not 0 <= value < limit for value, limit in zip(point, size)
            ) for point in pair
        ):
            raise ValueError("Set both marks within the frame")
    (sx, sy), (su, sv) = source_marks
    (tx, ty), (tu, tv) = target_marks
    source_length, desired_length = hypot(su - sx, sv - sy), hypot(tu - tx, tv - ty)
    if min(source_length, desired_length) < 1:
        raise ValueError("Separate the grip and tip marks by at least one pixel")
    if type(match_length) is not bool:
        raise ValueError("Match length must be a boolean")

    x, y = motion["source_grip_px"]
    if motion["mirror_reference"]:
        x = width - x
    pivot, authored_angle = (x, y), 0
    if record.get("pose_reference") is not None:
        artwork = motion["pose_references"][record["pose_reference"]]
        pivot, authored_angle = artwork["grip_px"], artwork["angle_degrees"]
    axis = atan2(sv - sy, su - sx)
    angle = axis - atan2(tv - ty, tu - tx)
    a, b = sx - pivot[0], sy - pivot[1]
    fit = {}
    if match_length:
        scale = desired_length / source_length
        ux, uy = cos(axis), sin(axis)
        extension = (a * ux + b * uy) * (scale - 1)
        a, b = a + extension * ux, b + extension * uy
        fit = {"axis_scale": scale, "axis_degrees": degrees(axis)}
    dx, dy = a * cos(angle) + b * sin(angle), -a * sin(angle) + b * cos(angle)
    direction = (authored_angle + degrees(angle) + 180) % 360 - 180
    return {**fit, "offset_px": [tx - x - dx, ty - y - dy], "angle_degrees": direction}


def render_equipment_atlas(base, reference, motion, pose_references=None):
    if not isinstance(motion, dict) or motion.get("schema_version") != 1:
        raise ValueError("Expected rigid motion schema_version 1")
    if any(type(motion[key]) is not bool for key in ("mirror_reference", "behind_body")):
        raise ValueError("Mirror and behind-body settings must be booleans")
    frame_size = motion["frame_size"]
    if not isinstance(frame_size, (list, tuple)) or len(frame_size) != 2 or any(type(v) is not int or v <= 0 for v in frame_size):
        raise ValueError("Frame size must contain two positive integers")
    size = tuple(frame_size)
    x, y = reference_center(reference, size, motion["source_grip_px"])
    if motion["mirror_reference"]:
        reference = ImageOps.mirror(reference)
        x = reference.width - x
    center = (x, y)
    slots = motion.get("pose_references", {})
    if not isinstance(slots, dict) or any(not valid_pose_reference_name(name) for name in slots):
        raise ValueError("Pose references must have valid, distinct slot names")
    pose_references = {} if pose_references is None else pose_references
    prepared = {None: (reference, center, 0)}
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
        slot = record.get("pose_reference")
        if slot is not None and not valid_pose_reference_name(slot):
            raise ValueError(f"Frame {index} has an invalid pose reference name")
        if slot not in prepared:
            if slot not in slots or slot not in pose_references:
                raise ValueError(f"Frame {index} needs the pose reference '{slot}'")
            art = pose_references[slot]
            metadata = slots[slot]
            if not isinstance(metadata, dict):
                raise ValueError(f"Pose reference '{slot}' needs a grip and angle")
            pivot = reference_center(art, size, metadata.get("grip_px"))
            authored_angle = metadata.get("angle_degrees")
            if type(authored_angle) not in (int, float) or not isfinite(authored_angle):
                raise ValueError(f"Pose reference '{slot}' has an invalid angle")
            prepared[slot] = (art, pivot, authored_angle)
        art, pivot, authored_angle = prepared[slot]
        dx, dy, angle = pose
        anchored_pose = (dx + (center[0] - pivot[0]), dy + (center[1] - pivot[1]), angle - authored_angle)
        if "axis_scale" in record:
            scale, axis = record["axis_scale"], record.get("axis_degrees")
            if (type(scale) not in (int, float) or not isfinite(scale) or scale <= 0 or not isfinite(1 / scale)
                    or type(axis) not in (int, float) or not isfinite(axis)):
                raise ValueError(f"Frame {index} has an invalid length adjustment")
            layer = stretched_pose_layer(art, pivot, anchored_pose, scale, axis)
        else:
            layer = pose_layer(art, pivot, anchored_pose)
        if rear:
            layer = behind_body(layer, visible_pixels(frame(base, motion, index, size)))
        equipment.paste(layer, (left, top))
    return equipment


def motion_layout(motion):
    return {"frame_size": motion["frame_size"],
            "frames": [{"xy": record["xy"], "duration_ms": record["duration_ms"]} for record in motion["frames"]]}


def export_rigid_motion(base_path: Path, reference_path: Path, motion_path: Path, output: Path,
                        pose_reference_paths: dict[str, Path] | None = None) -> None:
    motion = json.loads(motion_path.read_text())
    pose_reference_paths = pose_reference_paths or {}
    inputs = {path.resolve() for path in (base_path, reference_path, motion_path, *pose_reference_paths.values())}
    for name in ("equipment.png", "layout.json"):
        dest = output / name
        if dest.resolve() in inputs or (dest.exists() and any(dest.samefile(path) for path in inputs)):
            raise ValueError("Export would overwrite an input file")
    images = {name: rgba(path) for name, path in pose_reference_paths.items()}
    equipment = render_equipment_atlas(rgba(base_path), rgba(reference_path), motion, images)
    output.mkdir(parents=True, exist_ok=True)
    equipment.save(output / "equipment.png")
    save_json(output / "layout.json", motion_layout(motion))
