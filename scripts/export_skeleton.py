"""Export a generic, piecewise multilinear MakeHuman model without reading any clip data."""

from itertools import product
from pathlib import Path
import sys
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_mpfb_props import curl_sword_hand
from mpfb_equipment_designs import palm_basis

OUT = Path("runs/blender-skeleton/model")
BONES = (
    "root",
    "spine01",
    "upperarm01.R",
    "lowerarm01.R",
    "wrist.R",
    "upperarm01.L",
    "lowerarm01.L",
    "upperleg01.L",
    "lowerleg01.L",
    "upperleg01.R",
    "lowerleg01.R",
)


def export(index, values):
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    macro = TargetService.get_default_macro_info_dict()
    macro.update(zip(("height", "weight", "muscle", "gender"), values, strict=True))
    body = HumanService.create_human(macro_detail_dict=macro)
    rig = HumanService.add_builtin_rig(body, "default")
    bpy.context.view_layer.update()
    # Attachment axes in the rest armature. Use unit length, never the test weapon dimensions.
    grip, primary, cross, normal = palm_basis(rig)
    wrist = rig.pose.bones["wrist.R"]
    axis = np.array(wrist.bone.matrix_local.to_3x3())[:, 1]
    pivots = np.array([rig.pose.bones[b].head for b in BONES])
    curl_sword_hand(rig)
    bpy.context.view_layer.update()
    mat = np.array(wrist.matrix @ wrist.bone.matrix_local.inverted())
    palm = np.vstack([np.array(grip), primary, cross, normal]) @ mat[:3, :3].T
    palm[0] += mat[:3, 3]
    obj = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = obj.data
    xyz = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", xyz)
    other = {}
    if index == 40:
        mesh.calc_loop_triangles()
        faces = np.array([list(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
        groups = {}
        for g in obj.vertex_groups:
            bone = rig.pose.bones.get(g.name)
            if bone is None or not bone.bone.use_deform:
                continue
            ancestor = next((b.name for b in [bone, *bone.parent_recursive] if b.name in BONES), "root")
            groups[g.index] = BONES.index(ancestor)
        weights = np.zeros((len(mesh.vertices), len(BONES)))
        for v in mesh.vertices:
            for g in v.groups:
                if g.group in groups:
                    weights[v.index, groups[g.group]] += g.weight
        weights[weights.sum(1) == 0, 0] = 1
        weights /= weights.sum(1, keepdims=True)
        other = dict(faces=faces, weights=weights)
    np.savez(
        OUT / f"{index}.npz",
        points=np.vstack((xyz.reshape(-1, 3), pivots, palm, axis)),
        values=values,
        **other,
    )
    print("Template", index, len(mesh.vertices), flush=True)


if __name__ == "__main__":
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    OUT.mkdir(exist_ok=True, parents=True)
    worker = int(sys.argv[-1])
    for i, values in enumerate(product((0.3, 0.5, 0.7), repeat=4)):
        if i % 4 == worker:
            export(i, values)
