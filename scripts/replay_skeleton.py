"""Reanimate a MakeHuman in Blender from the fitted parameters, without the source poses."""

from pathlib import Path
import sys
import json
import numpy as np
import bpy
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_palm_anatomy import equipment, setup

ROOT = Path("runs/blender-skeleton")
JOINTS = [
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
]


def adjust_camera(body, rig, shape, projection, scale, u, v):
    """Register the regenerated neutral mesh to the interpolated one.

    MakeHuman sliders are nonlinear. A similarity fit from the frozen model
    to the regenerated body avoids assuming their heights are identical.
    """
    equipment.pose_rig(rig, [0.0] * 10)
    mesh = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    xyz = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get("co", xyz)
    source = xyz.reshape(-1, 3) @ projection.T
    weights = np.ones(1)
    for t in (np.asarray(shape) - 0.5) / 0.2:
        weights = np.kron(weights, [max(-t, 0), max(0, 1 - abs(t)), max(t, 0)])
    reference = sum(
        weights[i] * np.load(ROOT / f"model/{i}.npz")["points"][:-16] for i in np.flatnonzero(weights)
    )
    target = (reference @ projection.T) * scale + [u, v]
    centered = source - source.mean(0)
    ratio = (centered * (target - target.mean(0))).sum() / (centered**2).sum()
    offset = target.mean(0) - source.mean(0) * ratio
    return ratio, *offset


def replay(name, clip, method, save=False):
    size = 576
    yaw, pitch, scale, u, v = clip["camera"]
    body, rig, scene, camera = setup(clip["shape"], size, size / scale)
    c, s = np.cos(yaw), np.sin(yaw)
    right = np.array([c, s, 0])
    up = np.array([s * np.sin(pitch), -c * np.sin(pitch), np.cos(pitch)])
    back = np.cross(right, up)
    scale, u, v = adjust_camera(body, rig, clip["shape"], np.stack([right, -up]), scale, u, v)
    camera.data.ortho_scale = size / scale
    loc = right * (size / 2 - u) / scale + up * (v - size / 2) / scale + back * 5
    camera.matrix_world = Matrix(np.vstack([np.column_stack((right, up, back, loc)), [0, 0, 0, 1]]))
    dest = ROOT / ("playback" if method == "skeleton" else "regularized-playback") / name
    rows = []
    for i, angles in enumerate(clip["estimates"][method]["angles"]):
        scene.frame_set(i + 1)
        q = np.rad2deg(angles)
        q[3] = angles[3]
        equipment.pose_rig(rig, q)
        if save:
            for bone in JOINTS:
                joint = rig.pose.bones[bone]
                joint.keyframe_insert(
                    data_path="rotation_euler" if joint.rotation_mode == "XYZ" else "rotation_quaternion",
                    frame=i + 1,
                )
        scene.frame_set(i + 1)
        equipment.render(scene, dest / f"{i}.png")
        rows.append(
            [
                equipment.project(scene, camera, rig.matrix_world @ rig.pose.bones[k].head)[:2].tolist()
                for k in JOINTS
            ]
        )
    (dest / "joints.json").write_text(
        json.dumps(
            dict(
                joints=JOINTS,
                frames=rows,
                camera=[yaw, pitch, scale, u, v],
                poses=clip["estimates"][method]["angles"],
            )
        )
    )
    if save:
        scene.frame_start = 1
        scene.frame_end = len(rows)
        scene.render.fps = 8
        scene.frame_set(1)
        scene.render.filepath = "//output/"
        filename = "fitted.blend" if method == "skeleton" else "regularized.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str((ROOT / filename).resolve()))


if __name__ == "__main__":
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")
    tracks = json.loads((ROOT / "tracks.json").read_text())
    worker = int(sys.argv[-1])
    method = sys.argv[-2]
    if method not in ("skeleton", "regularized"):
        raise ValueError(method)
    for i, (name, clip) in enumerate(tracks["clips"].items()):
        if i % 4 == worker:
            replay(name, clip, method, name == "fresh-0/middle/hookreverse")
