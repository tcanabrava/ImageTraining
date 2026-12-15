"""Generate clean matched wrist sweeps on training rigs and a separate layered evaluation set."""

import argparse
import json
import math
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_palm_anatomy import equipment, fresh, landmarks, pilot, setup, train

ROOT = Path("runs/blender-wrist")
CFG = json.loads(Path("configs/blender-wrist.json").read_text())


def export(index):
    profile = f"train-{index:02}"
    target = ROOT / "extra"
    allowed = json.loads(Path("configs/blender-attachment-shortlists.json").read_text())["train_designs"]
    body, rig, scene, camera = setup(train.PROFILE_VALUES[index], train.SIZE, train.ORTHO_SCALE)
    items = train.training_items(rig, body, index)
    rows = []
    for j, az in enumerate((-45, -15, 20)):
        view = f"view-{j}"
        train.configure_style(scene, body, train.STYLES[(index + j) % 3])
        angle = math.radians(az)
        camera.location = (4.5 * math.sin(angle), -4.5 * math.cos(angle), 1.30 + 0.045 * (index % 4))
        pilot.aim(camera, (0, 0, 1.02))
        poses = [("neutral", -1, equipment.REFERENCES["neutral"])]
        for arm, _, values in train.geometry_poses(CFG["arm_count"], 28400 + 10 * index + j):
            for phase, twist in enumerate(CFG["train_twists"]):
                poses.append((arm, phase, (*values[:3], twist, *values[4:])))
        for arm, phase, values in poses:
            reference = phase < 0
            pose = arm if reference else f"{arm}-{phase}"
            equipment.pose_rig(rig, values)
            folder = Path(profile) / view / pose
            equipment.render(scene, target / folder / "base.png")
            joints = landmarks(rig, scene, camera)
            for name, (cat, parts) in items.items():
                if cat not in ("sword", "axe") or name.split("-", 2)[2] not in allowed:
                    continue
                rows.append(
                    dict(
                        body=profile,
                        view=view,
                        pose=pose,
                        clip=arm,
                        phase=phase,
                        reference=reference,
                        name=name,
                        category=cat,
                        folder=(folder / name).as_posix(),
                        landmarks=joints,
                        parts=[equipment.part_guide(scene, camera, parts[0])],
                    )
                )
    (target / profile / "frames.json").write_text(
        json.dumps(dict(size=train.SIZE, ortho_scale=train.ORTHO_SCALE, config=CFG, frames=rows))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument(
        "--centers", action="store_true", help="Render the separate crop perturbation cohort."
    )
    parser.add_argument("--held-palm", action="store_true", help="Render the encoder holdout experiment.")
    parser.add_argument("profiles", type=int, nargs="*")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    for profile in args.profiles:
        export(profile)
    if args.fresh:
        fresh(CFG, ROOT)
    if args.centers:
        fresh(json.loads(Path("configs/blender-centers.json").read_text()), Path("runs/blender-centers"))
    if args.held_palm:
        fresh(json.loads(Path("configs/blender-held-palm.json").read_text()), Path("runs/blender-held-palm"))
