"""Independent footwear meshes for Blender tests. Dimensions are in metres."""

from math import cos, sin, tau, copysign

import numpy as np

DESIGNS = ("block", "point", "flare")
CONFIRM = "armor"
FLEX = {"narrow": 0.04, "broad": 0.12}


def shin_weight(y, z, width):
    """Linear ankle band in local metres for a 40 cm shin. Keep the toe on the foot."""
    height = z - np.maximum(-y - 0.045, 0)
    return np.clip(0.5 + (height - 0.02) / (2 * width), 0.0, 1.0)


def binding(vertices, joints, groups, mode):
    """Keep the original rigid partition or vary only weights on the same vertices."""
    for bone, indices in groups.items():
        if mode == "rigid":
            yield bone, indices, 1.0
            continue
        side = bone[-1]
        foot, shin = "foot." + side, "lowerleg01." + side
        _, y, z = joints[foot]
        scale = (joints[shin][2] - z) / 0.40
        for i in indices:
            _, vy, vz = vertices[i]
            weight = float(shin_weight((vy - y) / scale, (vz - z) / scale, FLEX[mode]))
            if weight < 1:
                yield foot, [i], 1 - weight
            if weight > 0:
                yield shin, [i], weight


def pair(design, joints, outward=0.0):
    """Build a toe box and sole on the foot, and a separate shaft on the shin."""
    if design not in (*DESIGNS, CONFIRM, "rider"):
        raise ValueError(f"Unknown design {design}")
    vertices, faces, groups = [], [], {}
    n = 20

    def power(x, exponent):
        return copysign(abs(x) ** exponent, x)

    def loft(group, stations, section):
        start = len(vertices)
        for station in stations:
            for i in range(n):
                vertices.append(section(station, tau * i / n))
        groups.setdefault(group, []).extend(range(start, len(vertices)))
        faces.append(tuple(range(start + n - 1, start - 1, -1)))
        for row in range(start, len(vertices) - n, n):
            for i in range(n):
                a, b = row + i, row + (i + 1) % n
                faces.append((a, b, b + n, a + n))
        faces.append(tuple(range(len(vertices) - n, len(vertices))))

    for side in "LR":
        foot, shin = "foot." + side, "lowerleg01." + side
        x, y, z = joints[foot]
        kx, ky, kz = joints[shin]
        shift = outward if side == "L" else -outward
        x += shift
        kx += shift
        scale = (kz - z) / 0.40

        if design == CONFIRM:
            # A separate construction of overlapping chamfered plates.
            def plate(group, bounds, offset=0):
                front, back, width, bottom, top = bounds
                base = len(vertices)
                for h in (bottom, top):
                    for u, v in (
                        (-0.7, 0),
                        (0.7, 0),
                        (1, 0.18),
                        (1, 0.82),
                        (0.7, 1),
                        (-0.7, 1),
                        (-1, 0.82),
                        (-1, 0.18),
                    ):
                        vertices.append(
                            (
                                x + scale * (offset + u * width),
                                y + scale * (front + (back - front) * v),
                                z + scale * h,
                            )
                        )
                groups.setdefault(group, []).extend(range(base, base + 16))
                faces.append(tuple(range(base + 7, base - 1, -1)))
                faces.append(tuple(range(base + 8, base + 16)))
                for j in range(8):
                    a, b = base + j, base + (j + 1) % 8
                    faces.append((a, b, b + 8, a + 8))

            plate(foot, (-0.237, 0.088, 0.085, -0.105, -0.061))
            plate(foot, (-0.202, 0.074, 0.073, -0.064, 0.024))
            plate(foot, (-0.23, -0.105, 0.091, -0.064, 0.015))
            plate(foot, (-0.113, 0.065, 0.074, -0.05, 0.081))
            plate(shin, (-0.075, 0.064, 0.082, 0.018, 0.194))
            plate(shin, (-0.103, -0.041, 0.094, 0.084, 0.226))
            plate(shin, (-0.06, 0.044, 0.032, 0.055, 0.137), 0.09 if side == "L" else -0.09)
            continue

        def shoe(station, t):
            # Cross sections normal to the forward (-Y) axis.
            distance, width, low, high = station
            exponent = 0.44 if design == "block" else 0.72
            return (
                x + scale * width * power(cos(t), exponent),
                y - scale * distance,
                z + scale * (low + high + (high - low) * power(sin(t), exponent)) / 2,
            )

        def shaft(station, t):
            h, w, d = station
            fraction = h * scale / (kz - z)
            return (
                x + (kx - x) * fraction + scale * w * cos(t),
                y + (ky - y) * fraction + scale * d * sin(t),
                z + scale * h,
            )

        upper = [
            (-0.080, 0.046, -0.074, 0.042),
            (-0.045, 0.075, -0.077, 0.080),
            (0.034, 0.079, -0.078, 0.075),
            (0.108, 0.078, -0.077, 0.032),
        ]
        if design == "block":
            upper += [(0.196, 0.087, -0.076, 0.023), (0.224, 0.080, -0.074, 0.012)]
            sole = [(-0.087, 0.069), (0.004, 0.085), (0.12, 0.087), (0.214, 0.096), (0.235, 0.083)]
            loft(foot, [(d, w, -0.107, -0.056) for d, w in sole], shoe)
            tube = [(-0.034, 0.079, 0.084), (0.084, 0.083, 0.086), (0.12, 0.087, 0.09)]
        elif design == "point":
            upper += [
                (0.181, 0.066, -0.072, 0.009),
                (0.25, 0.041, -0.045, 0.029),
                (0.30, 0.022, 0.005, 0.066),
                (0.325, 0.007, 0.066, 0.094),
            ]
            tube = [(-0.035, 0.075, 0.082), (0.08, 0.069, 0.077), (0.218, 0.094, 0.1), (0.26, 0.096, 0.105)]
        elif design == "rider":
            # Rounded toe, raised heel and tall, close-fitting shaft.
            upper += [
                (0.171, 0.083, -0.084, 0.017),
                (0.214, 0.056, -0.076, -0.005),
                (0.235, 0.019, -0.059, -0.022),
            ]
            loft(
                foot,
                [
                    (-0.085, 0.045, -0.109, -0.045),
                    (-0.055, 0.068, -0.109, -0.045),
                    (0.009, 0.071, -0.109, -0.045),
                ],
                shoe,
            )
            tube = [
                (-0.035, 0.08, 0.084),
                (0.078, 0.063, 0.07),
                (0.195, 0.079, 0.089),
                (0.298, 0.086, 0.092),
                (0.324, 0.094, 0.102),
            ]
        else:
            upper += [(0.174, 0.080, -0.071, 0.009), (0.207, 0.045, -0.061, -0.013)]
            tube = [
                (-0.04, 0.075, 0.08),
                (0.04, 0.081, 0.09),
                (0.138, 0.082, 0.093),
                (0.184, 0.106, 0.114),
                (0.19, 0.136, 0.146),
                (0.238, 0.14, 0.15),
                (0.250, 0.127, 0.135),
            ]
        loft(foot, upper, shoe)
        loft(shin, tube, shaft)
    return vertices, faces, groups


def bind(rig, name, design, outward=0.0, mode="rigid"):
    import bpy

    joints = {b.name: tuple(b.head_local) for b in rig.data.bones}
    vertices, faces, groups = pair(design, joints, outward)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = rig.matrix_world
    weights = {bone: obj.vertex_groups.new(name=bone) for bone in groups}
    for bone, indices, weight in binding(vertices, joints, groups, mode):
        weights[bone].add(indices, weight, "REPLACE")
    obj.modifiers.new("Rig", "ARMATURE").object = rig
    return obj
