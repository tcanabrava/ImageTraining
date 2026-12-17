"""Emit evaluated Blender geometry in palm coordinates to the calling experiment."""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpfb_equipment_designs as gear


def geometry(name):
    create = gear.make_sword if name in gear.SWORDS else gear.make_axe
    mat = gear.material("reference", (0.5, 0.5, 0.5))
    (part,) = create(name, None, mat, mat)
    graph = bpy.context.evaluated_depsgraph_get()
    vertices, faces = [], []
    for obj in part.meshes:
        mesh = obj.evaluated_get(graph).data
        mesh.calc_loop_triangles()
        offset = len(vertices)
        faces.extend([[i + offset for i in tri.vertices] for tri in mesh.loop_triangles])
        vertices.extend([list(v.co) for v in mesh.vertices])
    return dict(vertices=vertices, faces=faces)


if __name__ == "__main__":
    # Use the original generators with an identity attachment in place of a moving wrist.
    anchor = bpy.data.objects.new("origin", None)
    bpy.context.collection.objects.link(anchor)
    gear.place_on_bone = lambda *args: anchor
    gear.palm_basis = lambda rig: (Vector((0, 0, 0)), Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
    print("MESHES=" + json.dumps({k: geometry(k) for k in (*gear.SWORDS, *gear.AXES)}))
