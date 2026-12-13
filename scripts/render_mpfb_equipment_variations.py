"""Render original game equipment variants on posed MakeHuman characters."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_mpfb_clothes as pilot
from mpfb_equipment_designs import make_collection
from render_mpfb_props import curl_sword_hand
from render_mpfb_sword_swing import configure_editor_preview


ROOT = Path("runs/mpfb-equipment-variations-576")
SIZE = 576
ORTHO_SCALE = 2.64
PROFILES = {
    "lean": {"height": 0.51, "weight": 0.43, "muscle": 0.67, "gender": 0.40},
    "broad": {"height": 0.70, "weight": 0.62, "muscle": 0.47, "gender": 0.59},
}
VIEWS = {"front": (0, -4.5, 1.33), "quarter": (-3, -3.6, 1.40)}
# Right arm pitch, sweep, elbow, wrist twist; left arm pitch, sweep,
# elbow; torso pitch, turn, and stride. References and tests are distinct.
REFERENCES = {
    "neutral": (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    "guard-reference": (-26, 34, 45, 0.26, -30, -10, -48, -5, 18, 12),
    "raised-reference": (-50, -45, 48, -0.34, -42, 25, -39, 5, -17, -15),
}
TESTS = {
    "advance": (-19, 13, 30, 0.12, -20, 10, -25, -8, 8, 25),
    "cross-body": (-40, 54, 53, 0.34, -47, -22, -32, 7, 24, 18),
    "raised": (-70, -23, 49, -0.25, -58, 12, -66, 4, -11, -18),
    "low-guard": (15, -28, 29, -0.19, -14, 28, -50, 16, -24, 12),
    "turn": (-26, -56, 20, -0.41, -26, 35, -29, -3, -32, -27),
    "recover": (16, 43, 41, 0.38, -17, -16, -38, 8, 14, -10),
}


def pose_rig(rig, values):
    pitch, sweep, elbow, wrist, left_pitch, left_sweep, left_elbow, lean, turn, stride = values
    pilot.set_pose(rig, {
        "upperarm01.R": (pitch, 0, sweep),
        "lowerarm01.R": (0, 0, elbow),
        "upperarm01.L": (left_pitch, 0, left_sweep),
        "lowerarm01.L": (0, 0, left_elbow),
        "spine01": (lean, 0, turn),
        "upperleg01.L": (stride, 0, 0),
        "upperleg01.R": (-stride, 0, 0),
        "lowerleg01.L": (-abs(stride) * 0.42, 0, 0),
        "lowerleg01.R": (-abs(stride) * 0.33, 0, 0),
    })
    curl_sword_hand(rig, wrist)
    bpy.context.view_layer.update()


def project(scene, camera, point):
    co = world_to_camera_view(scene, camera, point)
    return np.array([SIZE * co.x, SIZE * (1 - co.y), co.z])


def part_guide(scene, camera, part):
    transform = part.anchor.matrix_world
    origin = project(scene, camera, transform @ part.origin)
    axes = [project(scene, camera, transform @ (part.origin + axis)) - origin for axis in part.axes]
    return {"origin": origin.tolist(), "axes": [axis.tolist() for axis in axes]}


def body_depth(scene, camera, body):
    graph = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(body, graph)
    evaluated = body.evaluated_get(graph)
    outline = np.array([project(scene, camera, evaluated.matrix_world @ vertex.co)[:2]
                        for vertex in evaluated.data.vertices])
    left, top = np.maximum(0, np.floor(outline.min(axis=0)).astype(int))
    right, bottom = np.minimum(SIZE, np.ceil(outline.max(axis=0)).astype(int))
    camera_to_body = body.matrix_world.inverted() @ camera.matrix_world
    direction = (camera_to_body.to_3x3() @ Vector((0, 0, -1))).normalized()
    scale = camera.data.ortho_scale / SIZE
    depths = np.full((SIZE, SIZE), np.inf, dtype=np.float32)
    for y in range(top, bottom):
        screen_y = (SIZE / 2 - y - 0.5) * scale
        for x in range(left, right):
            screen_x = (x + 0.5 - SIZE / 2) * scale
            start = camera_to_body @ Vector((screen_x, screen_y, 0))
            hit, _, _, _ = tree.ray_cast(start, direction)
            if hit is not None:
                depths[y, x] = (body.matrix_world.to_3x3() @ (hit - start)).length
    return depths


def render(scene, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def flat_matte(scene, enabled):
    shading = scene.display.shading
    shading.light = "FLAT" if enabled else "STUDIO"
    shading.color_type = "OBJECT" if enabled else "MATERIAL"
    shading.show_cavity = not enabled
    shading.show_shadows = not enabled
    shading.show_specular_highlight = not enabled


def show(meshes, visible):
    for item in meshes:
        item.hide_render = not visible


def render_equipment(scene, camera, body, folder, parts, reference, restore_style=None):
    meshes = [mesh for part in parts for mesh in part.meshes]
    show(meshes, True)
    body.hide_render = True
    render(scene, folder / "unoccluded.png")
    if reference and len(parts) > 1:
        show(meshes, False)
        for index, part in enumerate(parts):
            show(part.meshes, True)
            render(scene, folder / f"part-{index}.png")
            show(part.meshes, False)
    body.hide_render = False
    if not reference:
        flat_matte(scene, True)
        render(scene, folder / "matte.png")
        if restore_style is None:
            flat_matte(scene, False)
        else:
            restore_style(scene)
    show(meshes, False)
    return [part_guide(scene, camera, part) for part in parts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    output = args.output.resolve()
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    references = {"neutral": REFERENCES["neutral"]} if args.smoke else REFERENCES
    tests = {"cross-body": TESTS["cross-body"]} if args.smoke else TESTS
    profiles = ("lean",) if args.smoke else PROFILES
    rows = []
    for profile in profiles:
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        macro = TargetService.get_default_macro_info_dict()
        macro.update(PROFILES[profile])
        body = HumanService.create_human(macro_detail_dict=macro)
        rig = HumanService.add_builtin_rig(body, "default")
        pilot.set_pose(rig, {})
        bpy.context.view_layer.update()
        collection = make_collection(rig, body)
        for _, parts in collection.values():
            for part in parts:
                show(part.meshes, False)
                for mesh in part.meshes:
                    mesh.color = (1, 1, 1, 1)
        body.color = (0, 0, 0, 1)
        if args.smoke:
            collection = {name: collection[name] for name in
                          ("curved-falchion", "bearded-axe", "kite-shield", "plate-harness")}
        _, _, scene, camera = pilot.configure_scene(body)
        configure_editor_preview(scene, SIZE)
        scene.view_settings.view_transform = "Standard"
        camera.data.ortho_scale = ORTHO_SCALE
        views = {"front": VIEWS["front"]} if args.smoke else VIEWS
        for view, location in views.items():
            camera.location = location
            pilot.aim(camera, (0, 0, 1.01))
            for pose, values in (references | tests).items():
                pose_rig(rig, values)
                folder = Path(profile) / view / pose
                dest = output / folder
                render(scene, dest / "base.png")
                reference = pose in references
                if not reference:
                    np.save(dest / "body-depth.npy", body_depth(scene, camera, body))
                for name, (category, parts) in collection.items():
                    guides = render_equipment(scene, camera, body, dest / name, parts, reference)
                    rows.append({"body": profile, "view": view, "pose": pose, "reference": reference,
                                 "name": name, "category": category, "folder": (folder / name).as_posix(),
                                 "parts": guides})
    (output / "frames.json").write_text(json.dumps({"size": SIZE, "ortho_scale": ORTHO_SCALE, "frames": rows},
                                                   indent=2) + "\n")


if __name__ == "__main__":
    main()
