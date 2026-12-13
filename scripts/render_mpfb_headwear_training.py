"""Render projected head anchors and held-out headwear references for the local editor."""

import json
import sys
from math import cos, radians, sin
from pathlib import Path
from random import Random

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_mpfb_clothes as pilot
from render_mpfb_grip_training import BLADE_BODIES, pose_sample
from render_mpfb_props import helmet, place_on_bone
from render_mpfb_sword_swing import configure_editor_preview


ROOT = Path("runs/mpfb-headwear-training").resolve()
SIZE = 384
VIEWS = {"front": 0, "right": 70, "back": 180, "left": -70}
PROFILES = {
    **{name: ("train", values) for name, values in BLADE_BODIES.items()},
    "calibration": ("calibration", {"height": 0.63, "weight": 0.53, "muscle": 0.32, "gender": 0.56}),
    "test-small": ("test", {"height": 0.43, "weight": 0.46, "muscle": 0.61, "gender": 0.64}),
    "test-tall": ("test", {"height": 0.73, "weight": 0.57, "muscle": 0.48, "gender": 0.37}),
}
ITEMS = {"helmet-cap": ((0.31, 0.44, 0.62), 0.95), "helmet-flared": ((0.64, 0.31, 0.15), 1.18)}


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


def main():
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    rng = Random(62177)
    records = []
    for profile, (split, values) in PROFILES.items():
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
                _, pieces = helmet(name, rig, head_top, pilot.material(name, color), scale)
                items[name] = pieces
        _, _, scene, camera = pilot.configure_scene(body)
        configure_editor_preview(scene, SIZE)
        camera.data.ortho_scale = 2.30
        count = 24 if split == "train" else 9
        for view, angle in VIEWS.items():
            azimuth = radians(angle + (rng.uniform(-17, 17) if split == "train" else 0))
            camera.location = (4.4 * sin(azimuth), -4.4 * cos(azimuth), rng.uniform(1.13, 1.63))
            pilot.aim(camera, (0, 0, 0.93))
            for index in range(count):
                pilot.set_pose(rig, posed_head(rng, index))
                bpy.context.view_layer.update()
                point = world_to_camera_view(scene, camera, anchor.matrix_world.translation)
                folder = Path(profile) / view / f"{index:03d}"
                (ROOT / folder).mkdir(parents=True, exist_ok=True)
                render(ROOT / folder / "base.png", scene)
                records.append({"folder": folder.as_posix(), "profile": profile, "split": split,
                                "view": view, "index": index, "head": [point.x * SIZE, (1 - point.y) * SIZE]})
                if items:
                    body.hide_render = True
                    for name, pieces in items.items():
                        for piece in pieces:
                            piece.hide_render = False
                        render(ROOT / folder / f"{name}.png", scene)
                        for piece in pieces:
                            piece.hide_render = True
                    body.hide_render = False
    (ROOT / "labels.json").write_text(json.dumps({"size": SIZE, "frames": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
