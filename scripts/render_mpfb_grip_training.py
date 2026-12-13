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
from render_mpfb_sword_swing import configure_editor_preview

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
BLADE_BODIES = {
    **BODIES,
    "short-lean": {"height": 0.35, "weight": 0.33, "muscle": 0.64, "gender": 0.61},
    "tall-broad": {"height": 0.80, "weight": 0.69, "muscle": 0.48, "gender": 0.39},
}
BLADE_SIZE = 384
KEYS = ("windup", "raise", "start", "mid", "follow", "recover")
TRAJECTORIES = {
    "forward": ((-53, -61, -22, 38, 69, 28), (-19, -36, -30, -15, 17, 26)),
    "reverse": ((66, 75, 38, -25, -68, -47), (15, -12, -32, -40, -23, 12)),
    "high": ((-49, -30, -8, 24, 47, 21), (-22, -66, -76, -43, 8, 21)),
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


def trajectory_samples(rng):
    for clip, (sweeps, pitches) in TRAJECTORIES.items():
        keys = []
        camera = (rng.uniform(-3.9, 0), rng.uniform(-5.3, -3.8), rng.uniform(1.19, 1.65))
        for index, (sweep, pitch) in enumerate(zip(sweeps, pitches)):
            pose = pose_sample(rng, index)
            pose["upperarm01.R"] = (pitch + rng.uniform(-5, 5), rng.uniform(-24, -10),
                                    sweep + rng.uniform(-5, 5))
            pose["spine01"] = (4, 0, sweep * 0.28)
            pose["lowerarm01.R"] = (-13, 0, rng.uniform(26, 47))
            keys.append((pose, rng.uniform(-0.4, 0.4)))
        for index, (pose, twist) in enumerate(keys):
            yield {"clip": clip, "frame": KEYS[index], "time": 4 * index}, pose, twist, camera
            if index == len(keys) - 1:
                continue
            following, next_twist = keys[index + 1]
            for step in (1, 2, 3):
                ratio = step / 4
                between = {bone: tuple(a + ratio * (b - a) for a, b in zip(angles, following[bone]))
                           for bone, angles in pose.items()}
                frame = f"{KEYS[index]}-to-{KEYS[index + 1]}-{step}"
                yield {"clip": clip, "frame": frame, "time": 4 * index + step}, between, (
                    twist + ratio * (next_twist - twist)
                ), camera


def random_samples(rng, count=POSES_PER_BODY):
    for index in range(count):
        pose = pose_sample(rng, index)
        twist = rng.uniform(-0.49, 0.49)
        camera = (rng.uniform(-3.9, 2.0), rng.uniform(-5.3, -3.8), rng.uniform(1.19, 1.65))
        yield {}, pose, twist, camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validation", action="store_true", help="Render separate confidence-calibration bodies.")
    mode.add_argument("--trajectories", action="store_true", help="Render motion clips on the calibration bodies.")
    mode.add_argument("--blade-basis", action="store_true", help="Render native clean frames with blade geometry labels.")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    seed = 9361 if args.trajectories else 8145 if args.validation else 4891
    rng = Random(seed)
    root = ROOT.with_name("mpfb-grip-trajectory-calibration") if args.trajectories else (
        ROOT.with_name("mpfb-grip-validation") if args.validation else ROOT
    )
    bodies = VALIDATION_BODIES if args.validation or args.trajectories else BODIES
    if args.blade_basis:
        root = ROOT.with_name("mpfb-blade-basis-training")
        bodies = BLADE_BODIES | VALIDATION_BODIES
        seed = 6249
        rng = Random(seed)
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
        style, scale = ("sword-crystal", 1.09) if args.blade_basis else ("grip-proxy", 1)
        anchor, pieces, points = sword(style, rig, material, material, material, scale)
        for obj in pieces:
            bpy.data.objects.remove(obj, do_unlink=True)
        _, _, scene, camera = pilot.configure_scene(body)
        camera.data.ortho_scale = 2.45
        if args.blade_basis:
            configure_editor_preview(scene, BLADE_SIZE)
        output = root / body_name
        output.mkdir(parents=True, exist_ok=True)
        calibration = args.blade_basis and body_name in VALIDATION_BODIES
        if args.trajectories or calibration:
            samples = trajectory_samples(rng)
        else:
            samples = random_samples(rng, 128 if args.blade_basis else POSES_PER_BODY)
        for index, (timing, pose, twist, camera_location) in enumerate(samples):
            pilot.set_pose(rig, pose)
            curl_sword_hand(rig, twist)
            camera.location = camera_location
            pilot.aim(camera, (0, 0, 0.92))
            bpy.context.view_layer.update()
            labels = {}
            for name in points if args.blade_basis else ("grip",):
                point = world_to_camera_view(scene, camera, anchor.matrix_world @ points[name])
                labels[name] = [round(point.x, 6), round(1 - point.y, 6)]
            relative = f"{body_name}/{index:03d}.png"
            scene.render.filepath = str(root / relative)
            bpy.ops.render.render(write_still=True)
            records.append({
                "image": relative, **labels,
                "angles": pose, "wrist_twist": twist, "camera": list(camera.location),
                **timing,
            })
            if args.blade_basis:
                records[-1].update({"body": body_name, "split": "calibration" if calibration else "train"})
    (root / "labels.json").write_text(json.dumps({
        "size": BLADE_SIZE if args.blade_basis else pilot.SIZE,
        "body_profiles": bodies, "seed": seed, "frames": records,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
