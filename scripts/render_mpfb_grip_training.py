"""Render clean body frames with projected grip labels for landmark training."""
import argparse
import json
import sys
from pathlib import Path
from random import Random

import bpy
from bpy_extras.object_utils import world_to_camera_view

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_mpfb_clothes as pilot
from render_mpfb_props import curl_sword_hand, sword

ROOT = Path("runs/mpfb-grip-training").resolve()
BODIES = {
    "compact": {"height": 0.39, "weight": 0.58, "muscle": 0.51, "gender": 0.48},
    "lean": {"height": 0.56, "weight": 0.27, "muscle": 0.57, "gender": 0.34},
    "broad": {"height": 0.75, "weight": 0.76, "muscle": 0.65, "gender": 0.57},
}
POSES_PER_BODY = 64
VALIDATION_BODIES = {
    "tall-light": {"height": 0.79, "weight": 0.42, "muscle": 0.49, "gender": 0.38},
    "short-heavy": {"height": 0.34, "weight": 0.68, "muscle": 0.59, "gender": 0.68},
}


def pose_sample(rng, index):
    sweep = rng.uniform(-76, 80)
    torso = rng.uniform(-25, 26)
    # Reserve several examples with a high elbow and with the hand across the torso.
    pitch = rng.uniform(-80, -37) if index % 3 == 0 else rng.uniform(-45, 28)
    return {
        "upperarm01.R": (pitch, rng.uniform(-35, 18), sweep),
        "lowerarm01.R": (rng.uniform(-26, 5), 0, rng.uniform(10, 68)),
        "spine01": (rng.uniform(-9, 14), 0, torso),
        "upperarm01.L": (rng.uniform(-32, 30), rng.uniform(-30, 0), rng.uniform(-32, 10)),
        "lowerarm01.L": (0, 0, rng.uniform(-45, 0)),
        "head": (rng.uniform(-17, 26), 0, torso / 3),
        "upperleg01.L": (rng.uniform(-26, 30), 0, rng.uniform(-12, 8)),
        "upperleg01.R": (rng.uniform(-26, 30), 0, rng.uniform(-8, 12)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", action="store_true", help="Render separate confidence-calibration bodies.")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    seed = 8145 if args.validation else 4891
    rng = Random(seed)
    root = ROOT.with_name("mpfb-grip-validation") if args.validation else ROOT
    bodies = VALIDATION_BODIES if args.validation else BODIES
    records = []
    for body_name, values in bodies.items():
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        macro = TargetService.get_default_macro_info_dict()
        macro.update(values)
        body = HumanService.create_human(macro_detail_dict=macro)
        rig = HumanService.add_builtin_rig(body, "default")
        bpy.context.view_layer.update()
        material = pilot.material("Temporary grip proxy", (0.25, 0.25, 0.25))
        anchor, pieces, points = sword("grip-proxy", rig, material, material, material, 1)
        for obj in pieces:
            bpy.data.objects.remove(obj, do_unlink=True)
        _, _, scene, camera = pilot.configure_scene(body)
        camera.data.ortho_scale = 2.45
        output = root / body_name
        output.mkdir(parents=True, exist_ok=True)
        for index in range(POSES_PER_BODY):
            pose = pose_sample(rng, index)
            twist = rng.uniform(-0.49, 0.49)
            pilot.set_pose(rig, pose)
            curl_sword_hand(rig, twist)
            camera.location = (rng.uniform(-3.9, 2.0), rng.uniform(-5.3, -3.8), rng.uniform(1.19, 1.65))
            pilot.aim(camera, (0, 0, 0.92))
            bpy.context.view_layer.update()
            grip = world_to_camera_view(scene, camera, anchor.matrix_world @ points["grip"])
            relative = f"{body_name}/{index:03d}.png"
            scene.render.filepath = str(root / relative)
            bpy.ops.render.render(write_still=True)
            records.append({
                "image": relative, "grip": [round(grip.x, 6), round(1 - grip.y, 6)],
                "angles": pose, "wrist_twist": twist, "camera": list(camera.location),
            })
    (root / "labels.json").write_text(json.dumps({
        "size": pilot.SIZE, "body_profiles": bodies, "seed": seed, "frames": records,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
