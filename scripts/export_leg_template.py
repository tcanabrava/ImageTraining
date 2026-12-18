"""Export one generic neutral MakeHuman lower body. No garment or test images are read."""

import sys
import bpy
import numpy as np


def export(path):
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService

    body = HumanService.create_human()
    rig = HumanService.add_builtin_rig(body, "default")
    bpy.context.view_layer.update()
    names = ("upperleg01", "lowerleg01", "foot", "toe1-1")
    joints = np.array([[rig.pose.bones[name + "." + side].head for name in names] for side in "LR"])
    obj = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = obj.data
    mesh.calc_loop_triangles()
    xyz = np.array([v.co for v in mesh.vertices])
    faces = np.array([list(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
    groups = {}
    for g in obj.vertex_groups:
        bone = rig.pose.bones.get(g.name)
        if bone and bone.bone.use_deform:
            chain = [b.name.split(".")[0] for b in [bone, *bone.parent_recursive]]
            groups[g.index] = next((names.index(k) for k in chain if k in names[:3]), 0)
    weights = np.zeros((len(xyz), 3))
    for v in mesh.vertices:
        for g in v.groups:
            if g.group in groups:
                weights[v.index, groups[g.group]] += g.weight
    weights[weights.sum(1) == 0, 0] = 1
    weights /= weights.sum(1, keepdims=True)
    faces = faces[(xyz[faces, 2].max(1) < joints[0, 0, 2]) & (xyz[faces, 0].min(1) > 0)]
    index, remap = np.unique(faces.ravel(), return_inverse=True)
    np.savez(
        path,
        joints=joints,
        xyz=xyz[index],
        weights=weights[index],
        faces=remap.reshape(-1, 3).astype(np.int32),
    )


if __name__ == "__main__":
    export(sys.argv[-1])
