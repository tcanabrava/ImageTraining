"""Reproject training joint labels and render an independent set of palm motions."""

import argparse
import json
import math
from pathlib import Path
from random import Random
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_mpfb_equipment_training as train
from render_mpfb_equipment_training import equipment, pilot

OUTPUT = Path("runs/blender-anatomy")
CONFIG = json.loads(Path("configs/blender-anatomy.json").read_text())


def setup(values, size, scale):
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    macro = TargetService.get_default_macro_info_dict()
    macro.update(zip(("height", "weight", "muscle", "gender"), values, strict=True))
    body = HumanService.create_human(macro_detail_dict=macro)
    rig = HumanService.add_builtin_rig(body, "default")
    pilot.set_pose(rig, {})
    bpy.context.view_layer.update()
    equipment.SIZE = size
    _, _, scene, camera = pilot.configure_scene(body)
    train.configure_editor_preview(scene, size)
    scene.view_settings.view_transform = "Standard"
    camera.data.ortho_scale = scale
    body.color = (0, 0, 0, 1)
    return body, rig, scene, camera


def landmarks(rig, scene, camera):
    return [
        equipment.project(scene, camera, rig.matrix_world @ rig.pose.bones[name].head)[:2].tolist()
        for name in CONFIG["landmarks"]
    ]


def labels(index):
    profile = f"train-{index:02}"
    manifest = Path("runs/mpfb-equipment-training-full") / profile / "frames.json"
    old = json.loads(manifest.read_text())
    body, rig, scene, camera = setup(train.PROFILE_VALUES[index], old["size"], old["ortho_scale"])
    parts = train.training_items(rig, body, index)
    original = {
        (r["view"], r["pose"], r["name"]): r["parts"][0] for r in old["frames"] if r["category"] == "sword"
    }
    design = next(name for name, (cat, _) in parts.items() if cat == "sword")
    part = parts[design][1][0]
    motion = list(train.clips(train.TRAIN_SEQUENCES, 8, Random(732 + index)))
    records = {}
    worst = 0.0
    for view_index, azimuth in enumerate((-45, -15, 20)):
        angle = math.radians(azimuth)
        camera.location = (4.5 * math.sin(angle), -4.5 * math.cos(angle), 1.30 + 0.045 * (index % 4))
        pilot.aim(camera, (0, 0, 1.02))
        view = f"view-{view_index}"
        for pose, _, values in motion + list(train.geometry_poses(96, 1770 + index * 10 + view_index)):
            equipment.pose_rig(rig, values)
            guide = equipment.part_guide(scene, camera, part)
            saved = original[view, pose, design]
            for a, b in [(guide["origin"], saved["origin"]), (guide["axes"][0], saved["axes"][0])]:
                worst = max(worst, float(np.linalg.norm(np.array(a[:2]) - b[:2])))
            if worst > 0.02:
                raise ValueError((profile, view, pose, worst, guide, saved))
            records[f"{profile}/{view}/{pose}"] = landmarks(rig, scene, camera)
    data = dict(size=old["size"], landmarks=CONFIG["landmarks"], max_error_px=worst, records=records)
    (OUTPUT / f"{profile}.json").write_text(json.dumps(data))
    print(profile, len(records), worst, flush=True)


def fresh(config=CONFIG, output=OUTPUT, *, profile_index=None):
    dest = output / "fresh"
    rows = []
    size, scale = 576, 2.64
    for i, values in enumerate(config["profiles"]):
        if profile_index is not None and i != profile_index:
            continue
        profile = f"fresh-{i}"
        body, rig, scene, camera = setup(values, size, scale)
        collection = equipment.make_collection(rig, body)
        for _, parts in collection.values():
            for part in parts:
                equipment.show(part.meshes, False)
                for mesh in part.meshes:
                    mesh.color = (1, 1, 1, 1)
        for view, location in config["views"].items():
            camera.location = location
            pilot.aim(camera, (0, 0, 1.01))
            poses = [("neutral", "reference", equipment.REFERENCES["neutral"])]
            for motion, (begin, end) in config["motions"].items():
                for j in range(config["phases"]):
                    timing = config.get("timing", {}).get(motion)
                    t = timing[j] if timing else j / (config["phases"] - 1)
                    values = tuple(a + (b - a) * t for a, b in zip(begin, end, strict=True))
                    control = config.get("controls", {}).get(motion)
                    if control is not None:
                        values = tuple(
                            (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t**2 * b
                            for a, c, b in zip(begin, control, end, strict=True)
                        )
                    if "wrist" in config:
                        values = (*values[:3], config["wrist"][motion][j], *values[4:])
                    poses.append((f"{motion}-{j}", motion, values))
            for pose, motion, values in poses:
                reference = motion == "reference"
                folder = Path(profile) / view / pose
                equipment.pose_rig(rig, values)
                equipment.render(scene, dest / folder / "base.png")
                for name in config["designs"]:
                    category, parts = collection[name]
                    guides = equipment.render_equipment(
                        scene, camera, body, dest / folder / name, parts, reference
                    )
                    rows.append(
                        dict(
                            body=profile,
                            view=view,
                            pose=pose,
                            clip=motion,
                            reference=reference,
                            name=name,
                            category=category,
                            folder=(folder / name).as_posix(),
                            parts=guides,
                            landmarks=landmarks(rig, scene, camera),
                        )
                    )
    manifest = "frames.json" if profile_index is None else f"fresh-{profile_index}.json"
    (dest / manifest).write_text(
        json.dumps(dict(size=size, ortho_scale=scale, frames=rows, config=config))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("indices", nargs="*", type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    OUTPUT.mkdir(exist_ok=True, parents=True)
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    for index in args.indices:
        labels(index)
    if args.fresh:
        fresh()
