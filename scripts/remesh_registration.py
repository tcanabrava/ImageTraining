"""Rebuild equipment on an oblique voxel grid and emit it through stdout."""

from pathlib import Path
import sys
import json

import bpy
from mathutils import Euler, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registration_meshes import gear, geometry


def remesh(shape, resolution):
    vertices = np.array(shape["vertices"])
    rotation = np.asarray(Euler((0.42, -0.51, 0.28)).to_matrix(), float)
    mesh = bpy.data.meshes.new("input")
    mesh.from_pydata((vertices @ rotation).tolist(), [], shape["faces"])
    mesh.update()
    obj = bpy.data.objects.new("voxelized", mesh)
    bpy.context.collection.objects.link(obj)
    rebuild = obj.modifiers.new("Merge into one surface", "REMESH")
    rebuild.mode = "VOXEL"
    rebuild.voxel_size = float(np.ptp(vertices, axis=0).max() / resolution)
    smooth = obj.modifiers.new("Soften edges", "SMOOTH")
    smooth.factor = 0.6
    smooth.iterations = 3
    graph = bpy.context.evaluated_depsgraph_get()
    output = obj.evaluated_get(graph).data
    output.calc_loop_triangles()
    xyz = np.array([v.co[:] for v in output.vertices]) @ rotation.T
    return dict(vertices=xyz.tolist(), faces=[list(t.vertices) for t in output.loop_triangles])


if __name__ == "__main__":
    anchor = bpy.data.objects.new("origin", None)
    bpy.context.collection.objects.link(anchor)
    gear.place_on_bone = lambda *args: anchor
    gear.palm_basis = lambda rig: (Vector((0, 0, 0)), Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
    for key in (*gear.SWORDS, *gear.AXES):
        print("REBUILT=" + json.dumps([key, remesh(geometry(key), int(sys.argv[-1]))]), flush=True)
