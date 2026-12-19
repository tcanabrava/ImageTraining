"""Measure foot clearance on posed MPFB meshes in Blender for synthetic controls."""

import bpy
import numpy as np
from mathutils import Vector


def vertices(body):
    bpy.context.view_layer.update()
    shape = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    xyz = np.empty(len(shape.data.vertices) * 3, np.float32)
    shape.data.vertices.foreach_get("co", xyz)
    matrix = np.array(shape.matrix_world)
    return xyz.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def foot_indices(body):
    # Keep vertex IDs from rest. Screen side and world X can change when stepping.
    rest = vertices(body)
    return [np.flatnonzero((rest[:, 2] < 0.18) & (sign * rest[:, 0] > 0)) for sign in (1, -1)]


def clearance(body, indices):
    z = vertices(body)[:, 2]
    return [float(z[ids].min()) for ids in indices]


def place(body, rig, indices):
    previous = clearance(body, indices)
    root = rig.pose.bones["root"]
    root.location += root.bone.matrix_local.to_quaternion().inverted() @ Vector((0, 0, -min(previous)))
    measured = clearance(body, indices)
    if abs(min(measured)) > 1e-4:
        raise ValueError(f"Sole did not reach zero height: {measured}")
    return dict(raw=previous, height=measured)


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from render_moving_legs import move, render

    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    root = Path(sys.argv[-1])
    data = json.loads((root / "poses.json").read_text())
    heights = {}
    for name, params in data["bodies"].items():
        render.clear_objects()
        macro = TargetService.get_default_macro_info_dict()
        macro.update(params)
        body = HumanService.create_human(macro_detail_dict=macro)
        rig = HumanService.add_builtin_rig(body, "default")
        indices = foot_indices(body)
        heights[name] = {}
        for step, angles in data["poses"].items():
            move(rig, angles)
            heights[name][step] = clearance(body, indices)
    (root / "heights.json").write_text(json.dumps(heights))
