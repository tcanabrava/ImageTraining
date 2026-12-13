"""Render projected head anchors and held-out headwear references for the local editor."""

import argparse
import json
import sys
from math import cos, radians, sin
from pathlib import Path
from random import Random

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_mpfb_clothes as pilot
from render_mpfb_grip_training import BLADE_BODIES, pose_sample
from render_mpfb_props import helmet, place_on_bone
from render_mpfb_sword_swing import configure_editor_preview


ROOT = Path("runs/mpfb-headwear-training").resolve()
PROJECTION_ROOT = ROOT.with_name("mpfb-headwear-projection-data")
REPLICATION_ROOT = ROOT.with_name("mpfb-headwear-projection-replication")
SIZE = 384
VIEWS = {"front": 0, "right": 70, "back": 180, "left": -70}
PROFILES = {
    **{name: ("train", values) for name, values in BLADE_BODIES.items()},
    "calibration": ("calibration", {"height": 0.63, "weight": 0.53, "muscle": 0.32, "gender": 0.56}),
    "test-small": ("test", {"height": 0.43, "weight": 0.46, "muscle": 0.61, "gender": 0.64}),
    "test-tall": ("test", {"height": 0.73, "weight": 0.57, "muscle": 0.48, "gender": 0.37}),
}
REPLICATION_PROFILES = {
    "replication-compact": ("test", {"height": 0.47, "weight": 0.72, "muscle": 0.41, "gender": 0.51}),
    "replication-lean": ("test", {"height": 0.77, "weight": 0.29, "muscle": 0.67, "gender": 0.46}),
}
ITEMS = {"helmet-cap": ((0.31, 0.44, 0.62), 0.95), "helmet-flared": ((0.64, 0.31, 0.15), 1.18)}
BANK_PITCHES = (-40, -26, -13, 0, 13, 26, 40)
BANK_YAWS = (-48, -32, -16, 0, 16, 32, 48)


def posed_head(rng, index):
    if index == 0:
        return {}
    pose = pose_sample(rng, index)
    pose["head"] = (rng.uniform(-22, 23), rng.uniform(-12, 12), rng.uniform(-22, 23))
    if index % 4 == 0:
        pose["upperarm01.R"] = (rng.uniform(-154, -120), -15, rng.uniform(-35, 18))
    return pose


def render(path, scene):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def project_anchor(scene, camera, anchor, neutral_orientation):
    point = world_to_camera_view(scene, camera, anchor.matrix_world.translation)
    camera_rotation = camera.matrix_world.to_quaternion()
    head_rotation = anchor.matrix_world.to_quaternion() @ neutral_orientation.inverted()
    rotation = (camera_rotation.inverted() @ head_rotation @ camera_rotation).to_matrix()
    return [point.x * SIZE, (1 - point.y) * SIZE], [list(row) for row in rotation]


def render_bank(root, profile, view, items, head_top, scene, camera, body):
    folder = root / "bank" / profile / view
    folder.mkdir(parents=True, exist_ok=True)
    reference = {name: anchor.matrix_world.copy() for name, (anchor, _) in items.items()}
    camera_axes = camera.matrix_world.to_quaternion().to_matrix().to_4x4()
    camera_inverse = camera_axes.inverted()
    move_to_head, move_from_head = Matrix.Translation(head_top), Matrix.Translation(-head_top)
    body.hide_render = True
    for pitch in BANK_PITCHES:
        for yaw in BANK_YAWS:
            if pitch == yaw == 0:
                continue  # The unmodified original reference is already on disk.
            rotation = Matrix.Rotation(radians(pitch), 4, "X") @ Matrix.Rotation(radians(yaw), 4, "Y")
            change = move_to_head @ camera_axes @ rotation @ camera_inverse @ move_from_head
            for name, (anchor, pieces) in items.items():
                anchor.matrix_world = change @ reference[name]
                for piece in pieces:
                    piece.hide_render = False
                render(folder / f"{name}-{pitch}-{yaw}.png", scene)
                for piece in pieces:
                    piece.hide_render = True
    for name, (anchor, _) in items.items():
        anchor.matrix_world = reference[name]
    body.hide_render = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--projection-bank", action="store_true", help="Replay existing poses for rotation labels and render reference views.")
    mode.add_argument("--projection-replication", action="store_true", help="Render a fresh, reserved headwear projection evaluation.")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    existing = {}
    if args.projection_bank:
        payload = json.loads((ROOT / "labels.json").read_text())
        existing = {row["folder"]: row for row in payload["frames"]}
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    rng = Random(19827 if args.projection_replication else 62177)
    profiles = REPLICATION_PROFILES if args.projection_replication else PROFILES
    render_root = REPLICATION_ROOT / "renders" if args.projection_replication else ROOT
    records = []
    for profile, (split, values) in profiles.items():
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        macro = TargetService.get_default_macro_info_dict()
        macro.update(values)
        body = HumanService.create_human(macro_detail_dict=macro)
        rig = HumanService.add_builtin_rig(body, "default")
        pilot.set_pose(rig, {})
        bpy.context.view_layer.update()
        # MPFB applies body-size changes through shape keys. Use the evaluated mesh
        # so the mount is placed on the visible head rather than on the template.
        evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        vertices = [evaluated.matrix_world @ vertex.co for vertex in evaluated.data.vertices]
        top = max(point.z for point in vertices)
        upper = [point.y for point in vertices if point.z > top - 0.12]
        head_top = Vector((0, (min(upper) + max(upper)) / 2, top))
        anchor = place_on_bone("Headwear marker", rig, "head", head_top)
        items = {}
        if split == "test":
            for name, (color, scale) in ITEMS.items():
                items[name] = helmet(name, rig, head_top, pilot.material(name, color), scale)
        _, _, scene, camera = pilot.configure_scene(body)
        configure_editor_preview(scene, SIZE)
        camera.data.ortho_scale = 2.30
        count = 24 if split == "train" else 9
        for view, angle in VIEWS.items():
            variation = 17 if split == "train" else (10 if args.projection_replication else 0)
            azimuth = radians(angle + (rng.uniform(-variation, variation) if variation else 0))
            camera.location = (4.4 * sin(azimuth), -4.4 * cos(azimuth), rng.uniform(1.13, 1.63))
            pilot.aim(camera, (0, 0, 0.93))
            for index in range(count):
                pilot.set_pose(rig, posed_head(rng, index))
                bpy.context.view_layer.update()
                if index == 0:
                    neutral_orientation = anchor.matrix_world.to_quaternion()
                point, rotation = project_anchor(scene, camera, anchor, neutral_orientation)
                folder = Path(profile) / view / f"{index:03d}"
                row = {"folder": folder.as_posix(), "profile": profile, "split": split,
                       "view": view, "index": index, "head": point}
                if args.projection_bank:
                    previous = existing[row["folder"]]
                    if max(abs(a - b) for a, b in zip(previous["head"], point)) > 0.001:
                        raise ValueError(f"Replayed head location differs from the original render for {folder}.")
                    records.append({**previous, "rotation": rotation})
                    if items and index == 0:
                        render_bank(PROJECTION_ROOT, profile, view, items, head_top, scene, camera, body)
                    continue
                (render_root / folder).mkdir(parents=True, exist_ok=True)
                render(render_root / folder / "base.png", scene)
                if args.projection_replication:
                    row["rotation"] = rotation
                records.append(row)
                if items:
                    body.hide_render = True
                    for name, (_, pieces) in items.items():
                        for piece in pieces:
                            piece.hide_render = False
                        render(render_root / folder / f"{name}.png", scene)
                        for piece in pieces:
                            piece.hide_render = True
                    body.hide_render = False
                if args.projection_replication and index == 0:
                    render_bank(REPLICATION_ROOT, profile, view, items, head_top, scene, camera, body)
    if args.projection_bank or args.projection_replication:
        root = REPLICATION_ROOT if args.projection_replication else PROJECTION_ROOT
        (root / "labels.json").write_text(json.dumps({"size": SIZE, "frames": records,
            "bank_pitches": BANK_PITCHES, "bank_yaws": BANK_YAWS}, indent=2) + "\n")
    else:
        (ROOT / "labels.json").write_text(json.dumps({"size": SIZE, "frames": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
