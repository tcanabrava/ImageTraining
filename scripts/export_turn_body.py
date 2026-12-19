"""Export the generic neutral body for estimating camera direction without clothing."""

import sys
import bpy
import numpy as np

if __name__ == "__main__":
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    from bl_ext.user_default.mpfb.services.humanservice import HumanService

    body = HumanService.create_human()
    rig = HumanService.add_builtin_rig(body, "default")
    bpy.context.view_layer.update()
    mesh = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    mesh.calc_loop_triangles()
    xyz = np.array([v.co for v in mesh.vertices])
    faces = np.array([list(t.vertices) for t in mesh.loop_triangles], dtype=np.int32)
    np.savez(sys.argv[-1], xyz=xyz, faces=faces)
