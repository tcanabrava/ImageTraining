"""Export posed characters, projected attachment guides, and independent equipment layers."""

import argparse
from functools import partial
import json
import math
import sys
from pathlib import Path
from random import Random

import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_mpfb_clothes as pilot
import render_mpfb_equipment_variations as equipment
from mpfb_equipment_designs import make_collection
from render_mpfb_sword_swing import configure_editor_preview


ROOT = Path("runs/mpfb-equipment-training")
SIZE = 384
ORTHO_SCALE = 2.85
STYLES = ("studio", "flat", "hard-edge")
PROFILE_VALUES = (
    (0.36, 0.30, 0.51, 0.35), (0.66, 0.36, 0.79, 0.69),
    (0.52, 0.69, 0.42, 0.70), (0.60, 0.52, 0.62, 0.24),
    (0.75, 0.45, 0.34, 0.51), (0.40, 0.49, 0.71, 0.76),
    (0.64, 0.64, 0.53, 0.43), (0.46, 0.58, 0.39, 0.64),
)
VALIDATION_VALUES = ((0.55, 0.33, 0.43, 0.55), (0.69, 0.58, 0.75, 0.33))
TRAIN_SEQUENCES = (
    ((5, -12, 12, -0.07, -22, 8, -31, -7, -9, -15), (-32, 24, 53, 0.28, -36, -10, -56, 4, 17, 26)),
    ((-51, -64, 24, -0.54, -44, 35, -28, 2, -30, -24), (-24, 52, 42, 0.38, -20, -12, -46, 9, 29, 24)),
    ((-76, -24, 53, -0.21, -54, 25, -44, -3, -13, -12), (-3, 60, 28, 0.45, -19, 7, -28, 12, 22, 16)),
    ((18, 19, 39, 0.28, -17, -34, -56, 13, 18, 19), (9, -35, 29, -0.25, -12, 38, -51, 16, -24, -18)),
)
VALIDATION_SEQUENCES = (
    ((-61, 43, 34, 0.22, -54, -5, -44, 11, 4, -24), (18, 26, 19, 0.35, -24, 33, -29, -5, 24, 15)),
    ((-11, -58, 32, -0.42, -31, 26, -63, 13, -26, 23), (-48, 23, 55, 0.11, -51, -28, -41, 5, 30, -22)),
)


def clips(templates, count, rng):
    for sequence, (first, last) in enumerate(templates):
        begin, end = [tuple(value + rng.uniform(-spread, spread)
                            for value, spread in zip(pose, (8, 8, 4, 0.07, 6, 6, 4, 4, 5, 5), strict=True))
                      for pose in (first, last)]
        for index in range(count):
            progress = index / max(count - 1, 1)
            ease = (1 - math.cos(math.pi * progress)) / 2
            pose = tuple(a + (b - a) * ease for a, b in zip(begin, end, strict=True))
            yield f"clip-{sequence}-{index:02}", f"clip-{sequence}", pose


def scale_variant(parts, rng):
    """Change actual proportions in each attachment's coordinates."""
    for part in parts:
        layout = [axis.normalized() for axis in part.axes]
        basis = Matrix(layout).transposed()
        spread = 0.11 if len(parts) > 1 else 0.22
        scale = Matrix.Diagonal(tuple(rng.choice((-1, 1)) * rng.uniform(0.06, spread) + 1 for _ in layout))
        change = basis @ scale @ basis.inverted()
        for mesh in part.meshes:
            relative = part.anchor.matrix_world.inverted() @ mesh.matrix_world
            inverse = relative.inverted()
            for vertex in mesh.data.vertices:
                vertex.co = inverse @ (part.origin + change @ (relative @ vertex.co - part.origin))
            mesh.data.update()
        part.axes = tuple(change @ axis for axis in part.axes)


def training_items(rig, body, variant):
    prototypes = make_collection(rig, body)
    chosen = {}
    by_category = {}
    for name, (category, parts) in prototypes.items():
        by_category.setdefault(category, []).append((name, parts))
        for part in parts:
            for mesh in part.meshes:
                mesh.color = (1, 1, 1, 1)
    for items in by_category.values():
        for index in range(2):
            name, parts = items[(variant * 2 + index) % len(items)]
            rng = Random(f"shape-{variant}-{name}")
            scale_variant(parts, rng)
            chosen[f"mesh-{variant:02}-{name}"] = (prototypes[name][0], parts)
    return chosen


def display_style(scene, style):
    equipment.flat_matte(scene, False)
    scene.display.shading.light = "STUDIO" if style == "studio" else "FLAT"
    scene.display.shading.show_cavity = style == "studio"
    scene.display.shading.show_shadows = style == "studio"
    scene.display.shading.show_specular_highlight = style == "studio"
    scene.display.render_aa = "OFF" if style == "hard-edge" else "5"


def configure_style(scene, body, style):
    display_style(scene, style)
    colors = {"studio": (0.32, 0.39, 0.46), "flat": (0.46, 0.32, 0.24), "hard-edge": (0.22, 0.38, 0.57)}
    pilot.assign_material(body, pilot.material(f"{style} mannequin", colors[style]))


def cohorts(scale):
    if scale == "smoke":
        return [("train", 0, PROFILE_VALUES[0]), ("validation", 8, VALIDATION_VALUES[0])]
    count = 4 if scale == "pilot" else 8
    return ([("train", index, values) for index, values in enumerate(PROFILE_VALUES[:count])]
            + [("validation", 8 + index, values) for index, values in enumerate(VALIDATION_VALUES)])


def geometry_poses(count, seed):
    rng = Random(seed)
    limits = ((-76, 24), (-67, 68), (7, 62), (-0.52, 0.52), (-60, 10),
              (-38, 41), (-68, -8), (-15, 20), (-35, 36), (-32, 32))
    for index in range(count):
        yield f"geometry-{index:03}", "geometry", tuple(rng.uniform(a, b) for a, b in limits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=("smoke", "pilot", "full"), default="pilot")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--geometry-poses", type=int, default=96, help="Additional clean training poses per view.")
    parser.add_argument("--cohort", type=int, action="append", help="Render only the specified numbered cohort.")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    groups = cohorts(args.scale)
    if args.cohort is not None:
        selected = set(args.cohort)
        if not selected <= {index for _, index, _ in groups}:
            parser.error("A requested cohort is outside the selected scale.")
        groups = [row for row in groups if row[1] in selected]
    output = args.output.resolve()
    equipment.SIZE = SIZE
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    frames_per_clip = {"smoke": 1, "pilot": 4, "full": 8}[args.scale]
    azimuths = (0,) if args.scale == "smoke" else (-38, 22) if args.scale == "pilot" else (-45, -15, 20)
    for split, index, values in groups:
        profile = f"{split}-{index:02}"
        manifest_path = output / profile / "frames.json"
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        macro = TargetService.get_default_macro_info_dict()
        macro.update(zip(("height", "weight", "muscle", "gender"), values, strict=True))
        body = HumanService.create_human(macro_detail_dict=macro)
        rig = HumanService.add_builtin_rig(body, "default")
        pilot.set_pose(rig, {})
        bpy.context.view_layer.update()
        collection = training_items(rig, body, index)
        _, _, scene, camera = pilot.configure_scene(body)
        configure_editor_preview(scene, SIZE)
        scene.view_settings.view_transform = "Standard"
        camera.data.ortho_scale = ORTHO_SCALE
        body.color = (0, 0, 0, 1)
        rows = []
        templates = TRAIN_SEQUENCES if split == "train" else VALIDATION_SEQUENCES
        motion = list(clips(templates, frames_per_clip, Random(732 + index)))
        if args.scale == "smoke":
            motion = motion[:2]
        references = [(name, "reference", pose) for name, pose in equipment.REFERENCES.items()]
        for view_index, azimuth in enumerate(azimuths):
            view = f"view-{view_index}"
            style = STYLES[(index + view_index) % len(STYLES)]
            configure_style(scene, body, style)
            restore_style = partial(display_style, style=style)
            angle = math.radians(azimuth)
            camera.location = (4.5 * math.sin(angle), -4.5 * math.cos(angle), 1.30 + 0.045 * (index % 4))
            pilot.aim(camera, (0, 0, 1.02))
            extra = list(geometry_poses(args.geometry_poses, 1770 + index * 10 + view_index))
            samples = references + motion
            if split == "train" and args.scale != "smoke":
                samples += extra
            for pose, clip, values in samples:
                equipment.pose_rig(rig, values)
                folder = Path(profile) / view / pose
                dest = output / folder
                equipment.render(scene, dest / "base.png")
                for name, (category, parts) in collection.items():
                    reference = clip == "reference"
                    if clip == "geometry":
                        guides = [equipment.part_guide(scene, camera, part) for part in parts]
                    else:
                        guides = equipment.render_equipment(scene, camera, body, dest / name, parts,
                                                            reference, restore_style)
                    rows.append({"body": profile, "split": split, "style": style, "view": view, "clip": clip,
                                 "pose": pose, "reference": reference, "name": name, "category": category,
                                 "folder": (folder / name).as_posix(), "parts": guides})
        payload = {"size": SIZE, "ortho_scale": ORTHO_SCALE, "scale": args.scale, "frames": rows}
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(manifest_path)


if __name__ == "__main__":
    main()
