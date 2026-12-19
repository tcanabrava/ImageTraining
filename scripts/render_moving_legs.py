"""Render boots on a translating rig, including lateral steps and upper body motion."""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_mpfb_clothes_expanded as render

set_angles = render.pilot.set_pose


def move(rig, values):
    if not values:
        set_angles(rig, {})
        return
    x, y, z, l, r, sl, sr, fl, fr, dl, dr, lean, swing, *turn = values
    toes = {}
    if len(turn) == 3:
        # Rotate the five toe bases about the foot's local transverse axis.
        for side, curl in zip("LR", turn[1:]):
            for digit in range(1, 6):
                toes[f"toe{digit}-1.{side}"] = (curl, 0, 0)
    elif len(turn) > 1:
        raise ValueError("Expected yaw followed by both toe bends")
    set_angles(
        rig,
        {
            "root": (0, 0, turn[0] if turn else 0),
            "upperleg01.L": (l, dl, 0),
            "upperleg01.R": (r, dr, 0),
            "lowerleg01.L": (sl, 0, 0),
            "lowerleg01.R": (sr, 0, 0),
            "foot.L": (fl, 0, 0),
            "foot.R": (fr, 0, 0),
            "spine01": (lean, 0, 0),
            "upperarm01.L": (swing, 0, 0),
            "upperarm01.R": (-swing, 0, 0),
            **toes,
        },
    )
    root = rig.pose.bones["root"]
    root.location = root.bone.matrix_local.to_quaternion().inverted() @ (Vector((x, y, z)) * 0.01)


if __name__ == "__main__":
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    render.ROOT = Path(sys.argv[-1])
    data = json.loads((render.ROOT / "poses.json").read_text())
    render.BODIES = data["bodies"]
    render.pilot.CAMERAS = data["views"]
    render.pilot.set_pose = move
    poses = {"reference": {"neutral": {}}, "holdout": data["poses"]}
    for name in data["bodies"]:
        render.render_body(
            HumanService, TargetService, name, data["styles"], poses,
            label_boot_sides=data.get("label_boot_sides", False),
            lights=data.get("lights"),
            ground_contact=data.get("ground_contact", False),
            export_geometry=data.get("export_geometry", False),
            isolated="--isolated" in sys.argv,
        )
