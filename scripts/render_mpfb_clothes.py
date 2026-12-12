"""Author four MakeClothes assets and render separate, pose-aligned RGBA layers."""
import json
import os
from itertools import product
from math import radians
from pathlib import Path
from random import Random

import bpy
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(os.environ.get("MPFB_CLOTHES_RUN", "runs/mpfb-clothes-pilot")).resolve()
POST_POSE_CLEARANCE = os.environ.get("MPFB_CLOTHES_CLEAN") == "1"
GARMENTS = {
    "boots": ("body", (0.18, 0.06, 0.025), 0.018),
    "pants": ("helper-tights", (0.04, 0.16, 0.35), 0.011),
    "jacket": ("helper-tights", (0.45, 0.06, 0.034), 0.026),
    "hat": ("body", (0.06, 0.31, 0.16), 0.025),
}
CAMERAS = {"front": (0, -4, 1.24), "three-quarter": (3, -3, 1.24)}
SIZE = 96


def garment_region(name, center):
    x, _, z = center
    if name == "boots":
        return z < 0.232
    if name == "pants":
        return 0.206 < z < 0.969 and abs(x) < 0.235
    if name == "jacket":
        return 0.922 < z < 1.363 and abs(x) < 0.425
    return z > 1.544


def garment_mesh(body, name, group_name, clearance, region=None):
    if region is None:
        def region(center):
            return garment_region(name, center)
    group_index = body.vertex_groups[group_name].index
    group_vertices = {v.index for v in body.data.vertices if any(g.group == group_index for g in v.groups)}
    faces = [list(face.vertices) for face in body.data.polygons
             if group_vertices.issuperset(face.vertices) and region(face.center)]
    indices = sorted({index for face in faces for index in face})
    mapping = {index: new_index for new_index, index in enumerate(indices)}
    coords = []
    for index in indices:
        vertex = body.data.vertices[index]
        coord = vertex.co + clearance * vertex.normal
        if name == "hat":
            # Make the lower edge project beyond the crown.
            flare = max(0, 1 - abs(vertex.co.z - 1.544) / 0.025)
            coord.x *= 1 + 0.25 * flare
            coord.y = (coord.y + 0.07) * (1 + 0.25 * flare) - 0.07
        coords.append(coord)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(coords, [], [[mapping[index] for index in face] for face in faces])
    mesh.update()
    garment = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(garment)
    garment.vertex_groups.new(name=group_name).add(list(range(len(coords))), 1.0, "REPLACE")
    return garment


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (*color, 1)
    return mat


def assign_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    for polygon in obj.data.polygons:
        polygon.material_index = 0
        polygon.use_smooth = True


def aim(obj, point):
    obj.rotation_euler = (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()


def add_light(name, location, energy, size):
    lamp = bpy.data.lights.new(name, "AREA")
    lamp.energy = energy
    lamp.size = size
    obj = bpy.data.objects.new(name, lamp)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    aim(obj, (0, 0, 0.9))


def pose_parameters():
    rng = Random(621)
    split = {"reference": {"neutral": {}}, "train": {}, "holdout": {}}
    for subset, count in (("train", 28), ("holdout", 10)):
        for idx in range(count):
            stride = rng.uniform(-32, 32)
            swing = rng.uniform(-32, 32)
            split[subset][f"{subset}-{idx:02d}"] = {
                "upperleg01.L": (stride, 0, 0),
                "upperleg01.R": (-stride, 0, 0),
                "lowerleg01.L": (-rng.uniform(1, 38), 0, 0),
                "lowerleg01.R": (-rng.uniform(1, 38), 0, 0),
                "foot.L": (rng.uniform(-13, 16), 0, 0),
                "foot.R": (rng.uniform(-13, 16), 0, 0),
                "upperarm01.L": (swing, rng.uniform(5, 37), 0),
                "upperarm01.R": (-swing, -rng.uniform(5, 37), 0),
                "lowerarm01.L": (0, 0, rng.uniform(-50, 0)),
                "lowerarm01.R": (0, 0, rng.uniform(0, 50)),
                "spine01": (rng.uniform(-13, 21), rng.uniform(-12, 12), 0),
                "head": (rng.uniform(-22, 32), rng.uniform(-14, 14), rng.uniform(-18, 18)),
            }
    return split


def set_pose(rig, pose):
    for bone in rig.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    for name, angles in pose.items():
        bone = rig.pose.bones[name]
        local_axes = bone.bone.matrix_local.to_quaternion().inverted()
        bone.rotation_mode = "QUATERNION"
        rotation = Quaternion()
        for axis, degrees in zip(((1, 0, 0), (0, 1, 0), (0, 0, 1)), angles):
            rotation = rotation @ Quaternion(local_axes @ Vector(axis), radians(degrees))
        bone.rotation_quaternion = rotation


def configure_scene(body):
    clay = material("Slate mannequin", (0.32, 0.39, 0.46))
    holdout = bpy.data.materials.new("Body holdout")
    holdout.use_nodes = True
    nodes = holdout.node_tree.nodes
    nodes.clear()
    holdout.node_tree.links.new(nodes.new("ShaderNodeHoldout").outputs[0],
                               nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    assign_material(body, clay)

    add_light("Key", (2, -3, 4), 390, 4)
    add_light("Fill", (-3, 0, 2.5), 260, 3)
    add_light("Rim", (1, 3, 3), 320, 3)
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Orthographic"))
    bpy.context.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1.98
    scene = bpy.context.scene
    scene.camera = camera
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    return clay, holdout, scene, camera


def render_layers(scene, dest, body, clay, holdout, garments, selected):
    body.data.materials[0] = clay
    scene.render.filepath = str(dest / "base.png")
    bpy.ops.render.render(write_still=True)
    body.data.materials[0] = holdout
    for name in selected:
        obj = garments[name]
        obj.hide_render = False
        scene.render.filepath = str(dest / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        obj.hide_render = True


def main():
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.clothesservice import ClothesService
    from bl_ext.user_default.mpfb.services.humanservice import HumanService

    asset_dir = ROOT / "makeclothes"
    asset_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    body = HumanService.create_human(mask_helpers=False)
    scale = ClothesService.get_reference_scale(body)
    for name, (group, _, clearance) in GARMENTS.items():
        # Match the shell to the original surface, then add its clearance
        # after skinning. The legacy pilot offset the mesh before matching.
        use_pose_clearance = POST_POSE_CLEARANCE and name != "hat"
        garment = garment_mesh(body, name, group, 0.0 if use_pose_clearance else clearance)
        checks = ClothesService.mesh_is_valid_as_clothes(garment, body)
        if not checks["all_checks_ok"]:
            raise ValueError(f"{name}: {checks}")
        print(f"MakeClothes matching {name}: {len(garment.data.vertices)} vertices", flush=True)
        binding = ClothesService.create_mhclo_from_clothes_matching(
            body, garment, properties_dict={"name": name, "description": "Synthetic fitting pilot"}
        )
        binding.write_mhclo(str(asset_dir / f"{name}.mhclo"), reference_scale=scale)
        bpy.data.objects.remove(garment, do_unlink=True)

    mask = body.modifiers.new("Hide helpers", "MASK")
    mask.vertex_group = "body"
    rig = HumanService.add_builtin_rig(body, "default")
    garments = {}
    for name, (_, color, clearance) in GARMENTS.items():
        obj = HumanService.add_mhclo_asset(str(asset_dir / f"{name}.mhclo"), body, subdiv_levels=0)
        if not any(mod.type == "ARMATURE" and mod.object == rig for mod in obj.modifiers):
            raise ValueError(f"Garment is missing its rig binding: {name}")
        if POST_POSE_CLEARANCE and name != "hat":
            offset = obj.modifiers.new("Clearance after posing", "DISPLACE")
            offset.direction = "NORMAL"
            offset.mid_level = 0.0
            offset.strength = clearance
        obj.hide_render = True
        assign_material(obj, material(name, color))
        garments[name] = obj

    clay, holdout, scene, camera = configure_scene(body)

    poses = pose_parameters()
    (ROOT / "poses.json").write_text(json.dumps({
        "poses": poses, "views": CAMERAS, "size": SIZE,
        "post_pose_clearance": POST_POSE_CLEARANCE,
    }, indent=2) + "\n")
    for subset, entries in poses.items():
        for (pose_name, pose), (view, location) in product(entries.items(), CAMERAS.items()):
            set_pose(rig, pose)
            camera.location = location
            aim(camera, (0, 0, 0.83))
            dest = ROOT / "renders" / subset / pose_name / view
            dest.mkdir(parents=True, exist_ok=True)
            render_layers(scene, dest, body, clay, holdout, garments, garments)

    set_pose(rig, {})
    body.data.materials[0] = clay
    for obj in garments.values():
        obj.hide_render = False
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "scene.blend"))


if __name__ == "__main__":
    main()
