"""Generate paired transparent MPFB pose renders in Blender."""
import json
import sys
from itertools import product
from math import cos, pi, radians, sin
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

rig_name = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "default"
out = Path("runs/mpfb-pose-pilot").resolve() / rig_name
out.mkdir(parents=True, exist_ok=True)
bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
from bl_ext.user_default.mpfb.services.humanservice import HumanService

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
body = HumanService.create_human()
rig = HumanService.add_builtin_rig(body, rig_name)
bpy.context.view_layer.update()

def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (*color, 1)
    return mat

clay = material("Slate mannequin", (0.32, 0.39, 0.46))
shell = material("Copper helmet", (0.63, 0.18, 0.065))
holdout = bpy.data.materials.new("Body occlusion mask")
holdout.use_nodes = True
nodes = holdout.node_tree.nodes
nodes.clear()
holdout.node_tree.links.new(nodes.new("ShaderNodeHoldout").outputs[0],
                           nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
body.data.materials.clear()
body.data.materials.append(clay)
for polygon in body.data.polygons:
    polygon.material_index = 0
    polygon.use_smooth = True

# Fit a simple open helmet shell around the upper part of the rest head.
head = rig.pose.bones["head"]
points = [body.matrix_world @ vertex.co for vertex in body.data.vertices]
top = max(p.z for p in points)
upper_head = [p for p in points if p.z > top - 0.135]
minimum = [min(p[axis] for p in upper_head) for axis in (0, 1)]
maximum = [max(p[axis] for p in upper_head) for axis in (0, 1)]
cx, cy = [(lo + hi) / 2 for lo, hi in zip(minimum, maximum)]
rx, ry = [(hi - lo) / 2 + 0.022 for lo, hi in zip(minimum, maximum)]
rim_z = top - 0.11
segments = 40
vertices = [(cx, cy, top + 0.037)]
for ring in range(1, 13):
    polar = (pi / 2) * ring / 12
    for segment in range(segments):
        theta = 2*pi*segment/segments
        vertices.append((cx + rx*sin(polar)*cos(theta),
                         cy + ry*sin(polar)*sin(theta),
                         rim_z + (top + 0.037-rim_z)*cos(polar)))
faces = [(0, 1+j, 1+(j+1)%segments) for j in range(segments)]
for ring in range(11):
    first = 1+ring*segments
    for j in range(segments):
        k = (j+1)%segments
        faces.append((first+j, first+segments+j, first+segments+k, first+k))
mesh = bpy.data.meshes.new("Open helmet shell")
mesh.from_pydata(vertices, [], faces)
mesh.update()
helmet = bpy.data.objects.new("Helmet", mesh)
bpy.context.collection.objects.link(helmet)
mesh.materials.append(shell)
for polygon in mesh.polygons:
    polygon.use_smooth = True
solidify = helmet.modifiers.new("Shell thickness", "SOLIDIFY")
solidify.thickness = 0.004
world = helmet.matrix_world.copy()
helmet.parent = rig
helmet.parent_type = "BONE"
helmet.parent_bone = head.name
bpy.context.view_layer.update()
helmet.matrix_world = world

def aim(obj, point):
    obj.rotation_euler = (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()

def light(name, location, energy, size):
    lamp = bpy.data.lights.new(name, "AREA")
    lamp.energy = energy
    lamp.shape = "DISK"
    lamp.size = size
    obj = bpy.data.objects.new(name, lamp)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    aim(obj, (0, 0, 0.9))

scene = bpy.context.scene
light("Key", (2, -3, 4), 390, 4)
light("Fill", (-3, 0, 2.5), 260, 3)
light("Rim", (1, 3, 3), 320, 3)
camera = bpy.data.objects.new("Orthographic camera", bpy.data.cameras.new("Orthographic camera"))
bpy.context.collection.objects.link(camera)
camera.data.type = "ORTHO"
camera.data.ortho_scale = 2.18
scene.camera = camera
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 8
scene.cycles.use_denoising = True
scene.render.resolution_x = scene.render.resolution_y = 256
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"

def rotate(name, axis, degrees):
    bone = rig.pose.bones[name]
    axis_local = bone.bone.matrix_local.to_quaternion().inverted() @ Vector(axis)
    bone.rotation_mode = "QUATERNION"
    bone.rotation_quaternion = Quaternion(axis_local, radians(degrees))

poses = {
    "neutral": {},
    "stride-left": {"upperleg01.L": 24, "upperleg01.R": -22, "lowerleg01.R": -25,
                    "upperarm01.L": -20, "upperarm01.R": 22, "head": -7},
    "stride-right": {"upperleg01.L": -22, "upperleg01.R": 24, "lowerleg01.L": -25,
                     "upperarm01.L": 22, "upperarm01.R": -20, "head": 7},
    "look-down": {"head": 28, "spine01": 12, "upperarm01.L": 20, "upperarm01.R": -12},
}
game_engine_bones = {
    "upperleg01.L": "thigh_l", "upperleg01.R": "thigh_r",
    "lowerleg01.L": "calf_l", "lowerleg01.R": "calf_r",
    "upperarm01.L": "upperarm_l", "upperarm01.R": "upperarm_r",
    "spine01": "spine_03",
}
views = {"front": (0, -4, 1.4), "side": (4, 0, 1.4), "three-quarter": (3, -3, 1.4)}
for pose, view in product(poses, views):
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    for name, degrees in poses[pose].items():
        rotate(game_engine_bones.get(name, name) if rig_name == "game_engine" else name,
               (1, 0, 0), degrees)
    camera.location = views[view]
    aim(camera, (0, 0, 0.86))
    folder = out / pose / view
    folder.mkdir(parents=True, exist_ok=True)
    for name, hidden, mat in (("base", True, clay), ("equipment", False, holdout)):
        helmet.hide_render = hidden
        body.data.materials[0] = mat
        scene.render.filepath = str(folder / f"{name}.png")
        bpy.ops.render.render(write_still=True)

for bone in rig.pose.bones:
    bone.matrix_basis = Matrix.Identity(4)
body.data.materials[0] = clay
helmet.hide_render = False
camera.location = views["three-quarter"]
aim(camera, (0, 0, 0.86))
bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"))
(out / "poses.json").write_text(json.dumps({"rig": rig_name, "poses": poses, "camera_locations": views}, indent=2) + "\n")
