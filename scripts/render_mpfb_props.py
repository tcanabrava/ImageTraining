"""Render stylized rigid game props as independent layers on a MakeHuman rig."""
import argparse
import json
import sys
from itertools import product
from math import cos, pi, sin
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_mpfb_clothes as pilot
from render_mpfb_clothes_expanded import pose_sets, projected_joints

ROOT = Path("runs/mpfb-props-pilot").resolve()
STYLES = {
    "helmet-cap": ("helmet", (0.32, 0.39, 0.55), 0.94),
    "helmet-ridge": ("helmet", (0.35, 0.18, 0.08), 1.12),
    "helmet-flared": ("helmet", (0.10, 0.33, 0.31), 1.24),
    "shield-round": ("shield", (0.20, 0.30, 0.46), 1.0),
    "shield-hex": ("shield", (0.45, 0.18, 0.11), 0.86),
    "shield-kite": ("shield", (0.17, 0.36, 0.20), 1.04),
    "sword-straight": ("sword", (0.42, 0.52, 0.65), 1.0),
    "sword-short": ("sword", (0.36, 0.43, 0.56), 0.76),
    "sword-crystal": ("sword", (0.18, 0.55, 0.70), 1.09),
}
HELD_OUT = {"helmet-flared", "shield-kite", "sword-crystal"}


def place_on_bone(name, rig, bone_name, rest_point):
    anchor = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(anchor)
    anchor.parent = rig
    anchor.parent_type = "BONE"
    anchor.parent_bone = bone_name
    bpy.context.view_layer.update()
    world = anchor.matrix_world.copy()
    world.translation = rest_point
    anchor.matrix_world = world
    return anchor


def mesh_part(name, parent, vertices, faces, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    obj.matrix_parent_inverse = parent.matrix_world.inverted()
    mesh.materials.append(mat)
    obj.hide_render = True
    return obj


def plate(name, parent, center, horizontal, vertical, outline, depth, mat):
    normal = horizontal.cross(vertical).normalized()
    vertices = [center + x * horizontal + y * vertical + offset * normal
                for offset in (-depth / 2, depth / 2) for x, y in outline]
    count = len(outline)
    faces = [tuple(reversed(range(count))), tuple(range(count, 2 * count))]
    faces += [(i, (i + 1) % count, (i + 1) % count + count, i + count) for i in range(count)]
    obj = mesh_part(name, parent, vertices, faces, mat)
    bevel = obj.modifiers.new("Soft corner", "BEVEL")
    bevel.width = depth * 0.18
    bevel.segments = 2
    return obj


def helmet(style, rig, head_top, mat, scale):
    anchor = place_on_bone(style, rig, "head", head_top)
    rim = head_top.z - 0.123
    crown = 0.085 if style == "helmet-ridge" else 0.045
    vertices = [head_top + Vector((0, 0, crown))]
    segments, rings = 24, 8
    for ring in range(1, rings + 1):
        angle = pi * ring / (2 * rings)
        flare = 1.10 if style == "helmet-flared" and ring == rings else 1.0
        for i in range(segments):
            theta = 2 * pi * i / segments
            vertices.append(Vector((
                head_top.x + 0.109 * sin(angle) * cos(theta) * scale * flare,
                head_top.y + 0.135 * sin(angle) * sin(theta) * scale * flare,
                rim + (head_top.z + crown - rim) * cos(angle),
            )))
    faces = [(0, 1 + i, 1 + (i + 1) % segments) for i in range(segments)]
    for ring in range(rings - 1):
        base = 1 + ring * segments
        faces.extend((base + i, base + i + segments, base + (i + 1) % segments + segments,
                      base + (i + 1) % segments) for i in range(segments))
    shell = mesh_part(style, anchor, vertices, faces, mat)
    for polygon in shell.data.polygons:
        polygon.use_smooth = True
    solidify = shell.modifiers.new("Shell thickness", "SOLIDIFY")
    solidify.thickness = 0.008
    return anchor, [shell]


def shield(style, rig, mat, accent, scale):
    wrist = rig.pose.bones["wrist.L"].head
    elbow = rig.pose.bones["lowerarm01.L"].head
    grip = wrist.lerp(elbow, 0.36)
    anchor = place_on_bone(style, rig, "lowerarm01.L", grip)
    normal = Vector((0, -1, 0))
    horizontal = wrist - elbow
    horizontal.y = 0
    horizontal.normalize()
    vertical = horizontal.cross(normal).normalized()
    center = grip + normal * 0.102
    if style == "shield-kite":
        outline = [(-0.15, 0.17), (0.15, 0.17), (0.16, -0.035), (0, -0.23), (-0.16, -0.035)]
    else:
        count = 24 if style == "shield-round" else 6
        outline = [(0.183 * cos(2 * pi * i / count), 0.20 * sin(2 * pi * i / count)) for i in range(count)]
    board = plate(style, anchor, center, horizontal, vertical,
                  [(x * scale, y * scale) for x, y in outline], 0.022, mat)
    boss = plate(style + "-boss", anchor, center + normal * 0.023, horizontal, vertical,
                 [(0.048 * cos(pi * i / 6), 0.048 * sin(pi * i / 6)) for i in range(12)],
                 0.035, accent)
    return anchor, [board, boss]


def sword(style, rig, blade_mat, trim, wrap, scale):
    bones = rig.pose.bones
    wrist = bones["wrist.R"].head
    index = bones["finger2-1.R"].head
    pinky = bones["finger5-1.R"].head
    palm = index.lerp(pinky, 0.45)
    # The handle passes across the palm in the knuckle direction.
    blade_axis = (index - pinky).normalized()
    width_axis = (palm - wrist).normalized()
    width_axis = (width_axis - blade_axis * width_axis.dot(blade_axis)).normalized()
    front = blade_axis.cross(width_axis).normalized()
    if front.y > 0:
        front.negate()
    grip = wrist.lerp(palm, 0.83) + front * 0.009
    anchor = place_on_bone(style, rig, "wrist.R", grip)
    guard_location = grip + 0.061 * blade_axis
    depth = 0.024
    length = 0.45 * scale
    half_width = 0.028 if style != "sword-crystal" else 0.042
    blade_shape = [(-half_width, 0), (half_width, 0), (half_width, length * 0.76),
                   (0, length), (-half_width, length * 0.76)]
    blade = plate(style, anchor, guard_location, width_axis, blade_axis, blade_shape, depth, blade_mat)
    guard = plate(style + "-guard", anchor, guard_location, width_axis, blade_axis,
                  [(-0.074, -0.014), (0.074, -0.014), (0.074, 0.012), (-0.074, 0.012)], 0.034, trim)
    handle = plate(style + "-handle", anchor, grip, width_axis, blade_axis,
                   [(-0.016, -0.065), (0.016, -0.065), (0.016, 0.061), (-0.016, 0.061)], 0.027, wrap)
    points = {
        "grip": grip, "guard": guard_location, "tip": guard_location + length * blade_axis,
        "blade_edge": guard_location + half_width * width_axis,
        "blade_face": guard_location + depth * front / 2,
    }
    to_local = anchor.matrix_world.inverted()
    return anchor, [blade, guard, handle], {name: to_local @ point for name, point in points.items()}


def curl_sword_hand(rig, twist=0.0):
    wrist = rig.pose.bones["wrist.R"]
    wrist.rotation_mode = "XYZ"
    wrist.rotation_euler.y = 1.0 + twist
    for finger in (2, 3, 4, 5):
        for segment, amount in ((1, 0.66), (2, 0.96), (3, 0.72)):
            bone = rig.pose.bones[f"finger{finger}-{segment}.R"]
            bone.rotation_mode = "XYZ"
            bone.rotation_euler.x = amount


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-only", action="store_true", help="Export sword landmarks for existing renders.")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    body = HumanService.create_human()
    rig = HumanService.add_builtin_rig(body, "default")
    bpy.context.view_layer.update()
    vertices = [body.matrix_world @ vertex.co for vertex in body.data.vertices]
    top = max(p.z for p in vertices)
    upper_head = [p for p in vertices if p.z > top - 0.12]
    center_y = (min(p.y for p in upper_head) + max(p.y for p in upper_head)) / 2
    accent = pilot.material("Metal trim", (0.43, 0.31, 0.14))
    wrap = pilot.material("Grip wrap", (0.095, 0.045, 0.028))
    props = {}
    anchors = {}
    swords = {}
    for style, (category, color, scale) in STYLES.items():
        mat = pilot.material(style, color)
        if category == "helmet":
            anchor, objects = helmet(style, rig, Vector((0, center_y, top)), mat, scale)
        elif category == "shield":
            anchor, objects = shield(style, rig, mat, accent, scale)
        else:
            anchor, objects, points = sword(style, rig, mat, accent, wrap, scale)
            swords[style] = anchor, points
        props[style] = objects
        anchors[category] = anchor

    ROOT.mkdir(parents=True, exist_ok=True)
    clay, holdout, scene, camera = pilot.configure_scene(body)
    camera.data.ortho_scale = 2.45
    poses = pose_sets()
    for subset, entries in poses.items():
        allowed = [style for style in props if subset != "train" or style not in HELD_OUT]
        numbered_poses = list(enumerate(entries.items()))
        for (index, (pose_name, pose)), (view, location) in product(numbered_poses, pilot.CAMERAS.items()):
            pilot.set_pose(rig, pose)
            curl_sword_hand(rig, 0 if subset == "reference" else 0.44 * sin(index * 1.19))
            camera.location = location
            pilot.aim(camera, (0, 0, 0.91))
            bpy.context.view_layer.update()
            dest = ROOT / "renders" / "neutral" / subset / pose_name / view
            if args.project_only and not (dest / "base.png").is_file():
                raise ValueError(f"No rendered base for {pose_name}/{view}")
            dest.mkdir(parents=True, exist_ok=True)
            sword_landmarks = {}
            for style, (anchor, points) in swords.items():
                if style not in allowed:
                    continue
                landmarks = {}
                for name, local_point in points.items():
                    point = world_to_camera_view(scene, camera, anchor.matrix_world @ local_point)
                    landmarks[name] = [round(point.x, 6), round(1 - point.y, 6)]
                sword_landmarks[style] = landmarks
            (dest / "sword-landmarks.json").write_text(json.dumps(sword_landmarks) + "\n")
            if args.project_only:
                continue
            data = {}
            for category, anchor in anchors.items():
                point = world_to_camera_view(scene, camera, anchor.matrix_world.translation)
                data[category] = [round(point.x, 6), round(1 - point.y, 6)]
            (dest / "anchors.json").write_text(json.dumps(data) + "\n")
            (dest / "joints.json").write_text(json.dumps(projected_joints(scene, camera, rig)) + "\n")
            body.data.materials[0] = clay
            scene.render.filepath = str(dest / "base.png")
            bpy.ops.render.render(write_still=True)
            body.data.materials[0] = holdout
            for style in allowed:
                for obj in props[style]:
                    obj.hide_render = False
                scene.render.filepath = str(dest / f"{style}.png")
                bpy.ops.render.render(write_still=True)
                for obj in props[style]:
                    obj.hide_render = True

    if args.project_only:
        return
    pilot.set_pose(rig, {})
    curl_sword_hand(rig)
    body.data.materials[0] = clay
    for style in HELD_OUT:
        for obj in props[style]:
            obj.hide_render = False
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "scene.blend"))
    metadata = {"poses": poses, "views": pilot.CAMERAS, "size": pilot.SIZE,
                "train_bodies": ["neutral"], "evaluation_bodies": ["neutral"],
                "styles": {name: {"category": category, "split": "holdout" if name in HELD_OUT else "train"}
                           for name, (category, _, _) in STYLES.items()}}
    (ROOT / "poses.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
