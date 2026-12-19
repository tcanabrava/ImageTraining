"""Render disjoint MakeClothes designs, body shapes, and pose sets."""
import json
import sys
from itertools import product
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from equipment_fitter.pose import LANDMARKS
import render_mpfb_clothes as pilot

ROOT = Path("runs/mpfb-clothes-expanded").resolve()
BODIES = {
    "neutral": {},
    "stocky": {"weight": 0.75, "muscle": 0.66, "height": 0.42},
    "slender": {"weight": 0.27, "muscle": 0.35, "height": 0.63},
}
# Each category has two training designs and one held-out design.
STYLES = {
    "boots": [
        ("ankle", 0.182, (0.25, 0.09, 0.035), 0.022),
        ("tall", 0.331, (0.12, 0.14, 0.28), 0.028),
        ("mid", 0.252, (0.24, 0.13, 0.095), 0.032),
    ],
    "pants": [
        ("long", 0.153, (0.04, 0.18, 0.35), 0.02),
        ("short", 0.534, (0.26, 0.24, 0.065), 0.024),
        ("cropped", 0.358, (0.21, 0.17, 0.36), 0.026),
    ],
    "jacket": [
        ("cropped", 0.993, (0.45, 0.06, 0.034), 0.035),
        ("long", 0.86, (0.14, 0.14, 0.39), 0.032),
        ("field", 0.902, (0.13, 0.31, 0.15), 0.048),
    ],
    "hat": [
        ("cap", 1.565, (0.07, 0.30, 0.16), 0.022),
        ("low-brim", 1.528, (0.32, 0.11, 0.09), 0.027),
        ("wide-brim", 1.544, (0.31, 0.24, 0.10), 0.048),
    ],
}


def style_region(category, cut, center):
    x, _, z = center
    if category == "boots":
        return z < cut
    if category == "pants":
        return cut < z < 0.969 and abs(x) < 0.235
    if category == "jacket":
        return cut < z < 1.363 and abs(x) < 0.425
    return z > cut


def pose_sets():
    original = pilot.pose_parameters()
    training = dict(list(original["train"].items())[:14])
    for n, angle in enumerate((-25, -10, 12, 28)):
        training[f"bend-{n}"] = {
            "upperleg01.L": (angle, 0, 0), "upperleg01.R": (angle, 0, 0),
            "lowerleg01.L": (-2 * abs(angle), 0, 0), "lowerleg01.R": (-2 * abs(angle), 0, 0),
            "spine01": (angle / 2, 0, 0), "head": (angle, 0, 0),
            "upperarm01.L": (0, -angle, angle), "upperarm01.R": (0, angle, -angle),
        }
    evaluation = dict(list(original["holdout"].items())[:4])
    evaluation["reach"] = {
        "upperarm01.L": (12, -32, 38), "upperarm01.R": (-12, 32, -38),
        "lowerarm01.L": (12, 0, -18), "spine01": (17, -14, 9), "head": (-20, 15, 0),
    }
    evaluation["crouch"] = {
        "upperleg01.L": (18, 0, 0), "upperleg01.R": (18, 0, 0),
        "lowerleg01.L": (-49, 0, 0), "lowerleg01.R": (-49, 0, 0),
        "spine01": (18, -8, 0), "head": (23, 0, 0),
    }
    return {"reference": {"neutral": {}}, "train": training, "holdout": evaluation}


def clear_objects():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def author_assets(HumanService, ClothesService, styles):
    body = HumanService.create_human(mask_helpers=False)
    scale = ClothesService.get_reference_scale(body)
    assets = ROOT / "makeclothes"
    assets.mkdir(parents=True, exist_ok=True)
    for name, spec in styles.items():
        category, cut = spec["category"], spec["cut"]
        group = pilot.GARMENTS[category][0]
        garment = pilot.garment_mesh(
            body, name, group, 0.012 if category == "hat" else 0,
            region=lambda center: style_region(category, cut, center),
        )
        checks = ClothesService.mesh_is_valid_as_clothes(garment, body)
        if not checks["all_checks_ok"]:
            raise ValueError(f"{name}: {checks}")
        print(f"MakeClothes matching {name}", flush=True)
        binding = ClothesService.create_mhclo_from_clothes_matching(
            body, garment, properties_dict={"name": name, "description": "Synthetic fitting style"}
        )
        binding.write_mhclo(str(assets / f"{name}.mhclo"), reference_scale=scale)
        bpy.data.objects.remove(garment, do_unlink=True)


def projected_joints(scene, camera, rig):
    result = {}
    for name in LANDMARKS:
        point = world_to_camera_view(scene, camera, rig.matrix_world @ rig.pose.bones[name].head)
        result[name] = [round(point.x, 6), round(1 - point.y, 6)]
    return result


def save_geometry(dest, camera, garments, selected, rig=None):
    """Optional scoring data. Preserve vertex correspondence and bind-pose side labels."""
    import numpy as np

    graph = bpy.context.evaluated_depsgraph_get()
    view = camera.matrix_world.inverted()
    scale = pilot.SIZE / camera.data.ortho_scale
    data = {}
    if rig is not None:
        # Rigid test boots only. Project rig-local metres to pixel x, y and forward depth.
        projection = np.array(view @ rig.matrix_world)[:3] * np.array([scale, -scale, -scale])[:, None]
        projection[:2, 3] += pilot.SIZE / 2
        bones = [rig.pose.bones[b + "." + s] for s in "LR" for b in ("lowerleg01", "foot")]
        data["camera"] = projection
        data["bones"] = np.stack([np.array(b.matrix @ b.bone.matrix_local.inverted()) for b in bones])
        data["ankles"] = np.array([b.bone.head_local for b in bones[1::2]])
    for name in selected:
        obj = garments[name].evaluated_get(graph)
        mesh = obj.data
        xyz = np.empty(3 * len(mesh.vertices), np.float32)
        mesh.vertices.foreach_get("co", xyz)
        transform = np.array(view @ obj.matrix_world)
        xy = xyz.reshape(-1, 3) @ transform[:2, :3].T + transform[:2, 3]
        data[name] = xy * [scale, -scale] + pilot.SIZE / 2
        if dest.parent.name == "neutral":
            mesh.calc_loop_triangles()
            if rig is not None:
                indices = {b.name: i for i, b in enumerate(bones)}
                groups = [indices[g.name] for g in obj.vertex_groups]
                if any(len(v.groups) != 1 or v.groups[0].weight != 1 for v in mesh.vertices):
                    raise ValueError("Expected rigid vertices")
                data[name + "_bone"] = np.array([groups[v.groups[0].group] for v in mesh.vertices])
                data[name + "_rest"] = np.array([v.co for v in garments[name].data.vertices])
            for side in (0, 1):
                data[name + str(side)] = np.array(
                    [list(t.vertices) for t in mesh.loop_triangles if t.material_index == side], np.int32
                )
    np.savez(dest / "geometry.npz", **data)


def render_body(HumanService, TargetService, body_name, styles, poses, *, label_boot_sides=False, lights=None,
                ground_contact=False, export_geometry=False, isolated=False):
    clear_objects()
    macro = TargetService.get_default_macro_info_dict()
    macro.update(BODIES[body_name])
    body = HumanService.create_human(macro_detail_dict=macro)
    rig = HumanService.add_builtin_rig(body, "default")
    garments = {}
    for name, spec in styles.items():
        if "loft" in spec:
            from loft_boots import bind
            obj = bind(rig, name, spec["loft"], spec["outward"], spec.get("binding", "rigid"))
        else:
            obj = HumanService.add_mhclo_asset(str(ROOT / "makeclothes" / f"{name}.mhclo"), body, subdiv_levels=0)
            if not any(mod.type == "ARMATURE" and mod.object == rig for mod in obj.modifiers):
                raise ValueError(f"Garment is missing its rig binding: {name}")
            offset = obj.modifiers.new("Clearance after posing", "DISPLACE")
            offset.direction = "NORMAL"
            offset.mid_level = 0.0
            offset.strength = spec["clearance"]
        obj.hide_render = True
        if label_boot_sides and spec["category"] == "boots":
            # Color the unposed mesh once. The material travels with the foot even at crossings.
            pilot.assign_material(obj, pilot.material(name + ".L", (0.8, 0.01, 0.01)))
            obj.data.materials.append(pilot.material(name + ".R", (0.01, 0.01, 0.8)))
            for polygon in obj.data.polygons:
                polygon.material_index = int(polygon.center.x < 0)
        else:
            pilot.assign_material(obj, pilot.material(name, spec["color"]))
        garments[name] = obj

    clay, holdout, scene, camera = pilot.configure_scene(body)
    if ground_contact:
        from sole_height import foot_indices, place
        feet = foot_indices(body)
    if lights is not None:
        for lamp in scene.objects:
            if lamp.type == "LIGHT":
                location, energy, size = lights[lamp.name]
                lamp.location = location
                lamp.data.energy = energy
                lamp.data.size = size
                pilot.aim(lamp, (0, 0, 0.9))
    for subset, entries in poses.items():
        if (body_name == "slender" and subset == "train") or (body_name == "stocky" and subset == "holdout"):
            continue
        selected = [name for name, spec in styles.items()
                    if spec["split"] == "train" or (subset != "train" and body_name != "stocky")]
        for (pose_name, pose), (view, location) in product(entries.items(), pilot.CAMERAS.items()):
            pilot.set_pose(rig, pose)
            camera.location = location
            pilot.aim(camera, (0, 0, 0.83))
            bpy.context.view_layer.update()
            dest = ROOT / "renders" / body_name / subset / pose_name / view
            dest.mkdir(parents=True, exist_ok=True)
            if ground_contact:
                contact = place(body, rig, feet)
                if not isolated:
                    (dest / "sole.json").write_text(json.dumps(contact) + "\n")
            joints = projected_joints(scene, camera, rig)
            if isolated:
                if joints != json.loads((dest / "joints.json").read_text()):
                    raise ValueError(f"Different pose for isolated render at {dest}")
                body.hide_render = True
                for name in selected:
                    garments[name].hide_render = False
                    scene.render.filepath = str(dest / f"isolated-{name}.png")
                    bpy.ops.render.render(write_still=True)
                    garments[name].hide_render = True
                body.hide_render = False
                continue
            (dest / "joints.json").write_text(json.dumps(joints) + "\n")
            if export_geometry:
                rigid = all("loft" in styles[k] and styles[k].get("binding", "rigid") == "rigid"
                            for k in selected)
                save_geometry(dest, camera, garments, selected, rig if rigid else None)
            pilot.render_layers(scene, dest, body, clay, holdout, garments, selected)


def main():
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.clothesservice import ClothesService
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    styles = {f"{category}-{name}": {"category": category, "cut": cut, "color": color,
                                   "clearance": clearance, "split": "holdout" if index == 2 else "train"}
              for category, group in STYLES.items()
              for index, (name, cut, color, clearance) in enumerate(group)}
    poses = pose_sets()
    ROOT.mkdir(parents=True, exist_ok=True)
    metadata = {"poses": poses, "views": pilot.CAMERAS, "size": pilot.SIZE,
                "styles": styles, "bodies": BODIES, "landmarks": LANDMARKS}
    clear_objects()
    author_assets(HumanService, ClothesService, styles)
    for body_name in BODIES:
        render_body(HumanService, TargetService, body_name, styles, poses)
    (ROOT / "poses.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
