"""Render a sword swing on a second MakeHuman body for 2D placement review."""
import argparse
import json
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_mpfb_clothes as pilot
from render_mpfb_props import curl_sword_hand, sword

ROOT = Path("runs/mpfb-sword-swing").resolve()
# Upper arm pitch and sweep, elbow bend, torso turn, and wrist twist.
SWING = {
    "neutral": (0, 0, 0, 0, 0),
    "windup": (-28, -63, 24, -23, -0.39),
    "raise": (-48, -42, 48, -20, -0.29),
    "start": (-35, -14, 58, -11, -0.06),
    "mid": (-22, 38, 42, 6, 0.26),
    "follow": (12, 72, 24, 21, 0.39),
    "recover": (22, 43, 35, 18, 0.21),
}
BACKHAND = {
    "neutral": (0, 0, 0, 0, 0),
    "windup": (18, 77, 29, 22, 0.43),
    "raise": (-6, 73, 23, 18, 0.31),
    "start": (-35, 44, 44, 8, 0.16),
    "mid": (-44, -12, 57, -9, -0.07),
    "follow": (-23, -66, 27, -27, -0.42),
    "recover": (6, -61, 31, -15, -0.30),
}
OVERHEAD = {
    "neutral": (0, 0, 0, 0, 0),
    "windup": (-24, -23, 53, -7, -0.24),
    "raise": (-58, -22, 64, -8, -0.37),
    "start": (-87, -10, 52, -10, -0.20),
    "mid": (-54, 19, 25, 4, 0.05),
    "follow": (13, 30, 30, 14, 0.28),
    "recover": (17, 26, 42, 17, 0.14),
}
DIAGONAL = {
    "neutral": (0, 0, 0, 0, 0),
    "windup": (-38, -66, 32, -19, -0.29),
    "raise": (-69, -46, 46, -17, -0.46),
    "start": (-63, -13, 45, -8, -0.02),
    "mid": (-22, 38, 23, 12, 0.32),
    "follow": (25, 68, 34, 24, 0.48),
    "recover": (11, 34, 34, 11, 0.20),
}
RETURN_CUT = {
    "neutral": (0, 0, 0, 0, 0),
    "windup": (-9, 52, 48, 21, 0.13),
    "raise": (6, 74, 44, 29, 0.41),
    "start": (-15, 54, 60, 16, 0.17),
    "mid": (-46, 1, 47, -4, -0.08),
    "follow": (-54, -58, 18, -23, -0.45),
    "recover": (-12, -43, 31, -17, -0.32),
}
INSIDE_SWEEP = {
    "neutral": (0, 0, 0, 0, 0),
    "windup": (12, -64, 34, -18, -0.25),
    "raise": (-43, -54, 51, -14, -0.49),
    "start": (-54, -20, 54, -6, -0.33),
    "mid": (-31, 26, 34, 9, 0.13),
    "follow": (10, 64, 27, 24, 0.43),
    "recover": (4, 51, 42, 17, 0.18),
}
HIGH_CROSS = {
    "neutral": (0, 0, 0, 0, 0),
    "windup": (-15, 57, 34, 19, 0.32),
    "raise": (-47, 45, 54, 12, 0.30),
    "start": (-73, 16, 43, 6, 0.11),
    "mid": (-64, -22, 33, -10, -0.13),
    "follow": (-11, -68, 23, -23, -0.43),
    "recover": (9, -49, 39, -15, -0.17),
}
MOTIONS = {"swing": SWING, "backhand": BACKHAND, "overhead": OVERHEAD,
           "diagonal": DIAGONAL, "return-cut": RETURN_CUT, "inside-sweep": INSIDE_SWEEP, "high-cross": HIGH_CROSS}
FRESH_PROFILES = {
    "diagonal": ({"height": 0.49, "weight": 0.48, "muscle": 0.77, "gender": 0.44}, (-2.4, -4.4, 1.28)),
    "return-cut": ({"height": 0.71, "weight": 0.53, "muscle": 0.38, "gender": 0.64}, (-0.85, -4.7, 1.37)),
    "inside-sweep": ({"height": 0.56, "weight": 0.58, "muscle": 0.59, "gender": 0.48}, (-2.0, -4.5, 1.40)),
    "high-cross": ({"height": 0.66, "weight": 0.42, "muscle": 0.64, "gender": 0.58}, (-0.65, -4.8, 1.32)),
}


def swing_frames(motion, inbetweens):
    frames = {}
    frame_times = {}
    keys = list(motion.items())
    for index, (name, angles) in enumerate(keys):
        frames[name] = angles
        frame_times[name] = index * (inbetweens + 1)
        if index == 0 or index == len(keys) - 1:
            continue
        next_name, next_angles = keys[index + 1]
        for step in range(1, inbetweens + 1):
            ratio = step / (inbetweens + 1)
            frame = f"{name}-to-{next_name}-{step}"
            frames[frame] = tuple(a + ratio * (b - a) for a, b in zip(angles, next_angles))
            frame_times[frame] = frame_times[name] + step
    return frames, frame_times


def body_visibility(body, camera, guides, resolution=pilot.SIZE, projected=None):
    """Approximate visibility at the sword's plane using the posed body only."""
    graph = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(body, graph)
    inverse_body = body.matrix_world.inverted()
    camera_matrix = camera.matrix_world
    direction = (camera_matrix.to_quaternion() @ Vector((0, 0, -1))).normalized()
    local_direction = (inverse_body.to_3x3() @ direction).normalized()
    normal = (guides["tip"] - guides["guard"]).cross(guides["blade_edge"] - guides["guard"]).normalized()
    denominator = direction.dot(normal)
    size = 2 * resolution
    visibility = np.ones((size, size), dtype=np.float32)
    if abs(denominator) < 1e-5:
        return visibility[::2, ::2].copy()
    x_bounds = y_bounds = (0, size)
    if projected is not None and resolution > pilot.SIZE:
        # The guide extents plus margin cover the handle and blade on the editor canvas.
        xy = np.array(list(projected.values()))
        left, top = np.maximum(0, np.floor((xy.min(axis=0) - 0.08) * size).astype(int))
        right, bottom = np.minimum(size, np.ceil((xy.max(axis=0) + 0.08) * size).astype(int))
        x_bounds, y_bounds = (left, right), (top, bottom)
    # A small depth allowance keeps the near surface of the thickened blade visible.
    for y in range(*y_bounds):
        screen_y = (0.5 - (y + 0.5) / size) * camera.data.ortho_scale
        for x in range(*x_bounds):
            screen_x = ((x + 0.5) / size - 0.5) * camera.data.ortho_scale
            start = camera_matrix @ Vector((screen_x, screen_y, 0))
            sword_distance = (guides["grip"] - start).dot(normal) / denominator
            hit, _, _, _ = tree.ray_cast(inverse_body @ start, local_direction)
            if hit is not None and (body.matrix_world @ hit - start).dot(direction) < sword_distance - 0.016:
                visibility[y, x] = 0
    return visibility.reshape(resolution, 2, resolution, 2).mean(axis=(1, 3))


def configure_editor_preview(scene, resolution):
    scene.render.resolution_x = scene.render.resolution_y = resolution
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = "BOTH"
    scene.display.render_aa = "8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-only", action="store_true", help="Export guides for the existing swing renders.")
    parser.add_argument("--inbetweens", type=int, default=0, help="Render extra frames between swing poses.")
    parser.add_argument("--motion", choices=MOTIONS, default="swing")
    parser.add_argument("--resolution", type=int, default=pilot.SIZE, help="Native render size in pixels.")
    parser.add_argument("--editor-preview", action="store_true", help="Use studio lighting for interactive review.")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.inbetweens < 0:
        parser.error("--inbetweens cannot be negative")
    if not 2 <= args.resolution <= 512:
        parser.error("--resolution must be between 2 and 512")
    root = ROOT if args.motion == "swing" else ROOT.with_name(f"mpfb-sword-{args.motion}")
    if args.inbetweens:
        root = root.with_name(f"{root.name}-inbetweens-{args.inbetweens}")
    if args.resolution != pilot.SIZE:
        root = root.with_name(f"{root.name}-{args.resolution}px")
    if args.editor_preview:
        root = root.with_name(f"{root.name}-editor")
    motion = MOTIONS[args.motion]
    frames, frame_times = swing_frames(motion, args.inbetweens)
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    macro = TargetService.get_default_macro_info_dict()
    macro.update({"height": 0.62, "weight": 0.71, "muscle": 0.72, "gender": 0.62})
    if args.motion != "swing":
        macro.update({"height": 0.69, "weight": 0.36, "muscle": 0.43, "gender": 0.43})
    camera_location = (-3, -4, 1.38) if args.motion == "swing" else (-1.6, -4.7, 1.48)
    if args.motion in FRESH_PROFILES:
        body_profile, camera_location = FRESH_PROFILES[args.motion]
        macro.update(body_profile)
    body = HumanService.create_human(macro_detail_dict=macro)
    rig = HumanService.add_builtin_rig(body, "default")
    bpy.context.view_layer.update()
    blade = pilot.material("Blue crystal", (0.18, 0.55, 0.70))
    metal = pilot.material("Metal trim", (0.43, 0.31, 0.14))
    wrap = pilot.material("Grip wrap", (0.095, 0.045, 0.028))
    anchor, pieces, points = sword("sword-crystal", rig, blade, metal, wrap, 1.09)
    clay, holdout, scene, camera = pilot.configure_scene(body)
    scene.render.resolution_x = scene.render.resolution_y = args.resolution
    if args.editor_preview:
        configure_editor_preview(scene, args.resolution)
    elif args.resolution > pilot.SIZE:
        scene.cycles.samples = 24
    camera.data.ortho_scale = 2.45
    camera.location = camera_location
    pilot.aim(camera, (0, 0, 0.94))

    for name, (pitch, sweep, elbow, torso, twist) in frames.items():
        pose = ({
            "upperarm01.R": (pitch, -22, sweep),
            "lowerarm01.R": (-16, 0, elbow),
            "upperarm01.L": (8, -15, -12),
            "spine01": (4, 0, torso),
            "head": (0, 0, torso / 3),
            "upperleg01.L": (13, 0, -8),
            "upperleg01.R": (-9, 0, 6),
            "lowerleg01.L": (-11, 0, 0),
        } if name != "neutral" else {})
        pilot.set_pose(rig, pose)
        curl_sword_hand(rig, twist)
        bpy.context.view_layer.update()
        folder = root / "renders" / name
        folder.mkdir(parents=True, exist_ok=True)
        for obj in pieces:
            obj.hide_render = True
        body.data.materials[0] = clay
        if not args.geometry_only:
            scene.render.filepath = str(folder / "base.png")
            bpy.ops.render.render(write_still=True)
        projected = {}
        guides = {label: anchor.matrix_world @ local for label, local in points.items()}
        for label, world in guides.items():
            point = world_to_camera_view(scene, camera, world)
            projected[label] = [round(point.x, 6), round(1 - point.y, 6)]
        (folder / "width-landmarks.json").write_text(json.dumps(projected) + "\n")
        np.save(folder / "body-visibility.npy", body_visibility(body, camera, guides, args.resolution, projected))
        for obj in pieces:
            obj.hide_render = False
        if name == "neutral":
            body.hide_render = True
            scene.render.filepath = str(folder / "unoccluded-reference.png")
            bpy.ops.render.render(write_still=True)
            body.hide_render = False
        if args.geometry_only:
            continue
        (folder / "landmarks.json").write_text(json.dumps(projected) + "\n")
        if args.editor_preview:
            body.hide_render = True
            scene.render.filepath = str(folder / "unoccluded-equipment.png")
        else:
            body.data.materials[0] = holdout
            scene.render.filepath = str(folder / "sword-crystal.png")
        bpy.ops.render.render(write_still=True)
        body.hide_render = False

    if args.geometry_only:
        return
    body.data.materials[0] = clay
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "scene.blend"))
    (root / "poses.json").write_text(json.dumps({
        "body_macro": macro, "poses": list(frames), "frame_times": frame_times, "key_poses": list(motion),
        "motion": args.motion, "resolution": args.resolution, "editor_preview": args.editor_preview,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
