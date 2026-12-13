"""Original game equipment meshes for the multi-category sprite benchmark."""

from dataclasses import dataclass
from math import copysign, cos, pi, sin

import bpy
from mathutils import Vector

from render_mpfb_clothes import material
from render_mpfb_props import mesh_part, place_on_bone, plate


SWORDS = {
    "arming-sword": ((0.55, 0.65, 0.72), 0.43, 0.029, 0.075),
    "leaf-sword": ((0.26, 0.55, 0.52), 0.50, 0.050, 0.083),
    "curved-falchion": ((0.53, 0.54, 0.62), 0.46, 0.064, 0.065),
    "tapered-longsword": ((0.67, 0.69, 0.77), 0.61, 0.030, 0.102),
}
AXES = {
    "bearded-axe": ((0.48, 0.58, 0.65), 0.39, 0.110),
    "double-crescent-axe": ((0.45, 0.54, 0.65), 0.47, 0.138),
    "broad-axe": ((0.68, 0.62, 0.52), 0.43, 0.145),
    "small-hatchet": ((0.43, 0.50, 0.56), 0.28, 0.077),
}
SHIELDS = {
    "round-boss-shield": ((0.32, 0.17, 0.081), 0.185, 0.183),
    "kite-shield": ((0.19, 0.37, 0.55), 0.156, 0.255),
    "heater-shield": ((0.50, 0.16, 0.12), 0.170, 0.189),
    "pavise-shield": ((0.23, 0.38, 0.25), 0.152, 0.291),
}
ARMORS = {
    "plate-harness": ((0.45, 0.54, 0.66), 0.034,
                      [(-0.49, 0.92), (-0.38, 0.88), (-0.09, 0.93), (0.28, 1.04), (0.49, 0.92)]),
    "brigandine-vest": ((0.43, 0.104, 0.105), 0.021,
                       [(-0.43, 0.89), (-0.27, 0.92), (0.07, 0.97), (0.35, 0.99), (0.48, 0.90)]),
    "mail-hauberk": ((0.25, 0.31, 0.34), 0.028,
                    [(-0.72, 1.04), (-0.48, 0.95), (-0.24, 0.90), (0.23, 1.00), (0.47, 0.92)]),
    "lamellar-coat": ((0.48, 0.30, 0.14), 0.035,
                      [(-0.64, 1.09), (-0.41, 0.98), (-0.14, 0.93), (0.27, 1.02), (0.45, 0.91)]),
}


@dataclass
class Part:
    anchor: object
    meshes: list
    origin: Vector
    axes: tuple


def anchored_part(anchor, meshes, origin, axes):
    local = anchor.matrix_world.inverted()
    return Part(anchor, meshes, local @ origin, tuple(local.to_3x3() @ axis for axis in axes))


def palm_basis(rig):
    bones = rig.pose.bones
    wrist = bones["wrist.R"].head
    index = bones["finger2-1.R"].head
    pinky = bones["finger5-1.R"].head
    palm = index.lerp(pinky, 0.45)
    long_axis = (index - pinky).normalized()
    cross = (palm - wrist).normalized()
    cross = (cross - long_axis * long_axis.dot(cross)).normalized()
    normal = long_axis.cross(cross).normalized()
    front = normal if normal.y < 0 else -normal
    return wrist.lerp(palm, 0.83) + front * 0.009, long_axis, cross, normal


def make_sword(name, rig, trim, leather):
    color, length, width, guard_width = SWORDS[name]
    grip, axis, cross, normal = palm_basis(rig)
    anchor = place_on_bone(name, rig, "wrist.R", grip)
    guard = grip + axis * 0.067
    outlines = {
        "arming-sword": [(-1, 0), (1, 0), (0.82, 0.8), (0, 1), (-0.82, 0.8)],
        "leaf-sword": [(-0.57, 0), (0.57, 0), (0.98, 0.47), (0.83, 0.72), (0, 1),
                       (-0.83, 0.72), (-0.98, 0.47)],
        "curved-falchion": [(-0.36, 0), (0.39, 0), (0.87, 0.39), (1.24, 0.71), (0.69, 1),
                            (0.09, 0.82), (-0.27, 0.53)],
        "tapered-longsword": [(-1.0, 0), (1.0, 0), (0.50, 0.79), (0, 1), (-0.50, 0.79)],
    }
    depth = 0.015 if name == "tapered-longsword" else 0.022
    blade = plate(name, anchor, guard, cross, axis,
                  [(x * width, y * length) for x, y in outlines[name]], depth, material(name, color))
    hilt = plate(f"{name}-guard", anchor, guard, cross, axis,
                 [(-guard_width, -0.024), (guard_width, -0.024), (guard_width * 0.74, 0.009),
                  (-guard_width * 0.74, 0.009)], 0.036, trim)
    handle = plate(f"{name}-hilt", anchor, grip, cross, axis,
                   [(-0.015, -0.075), (0.015, -0.075), (0.014, 0.066), (-0.014, 0.066)], 0.026, leather)
    pommel = plate(f"{name}-pommel", anchor, grip - axis * 0.080, cross, axis,
                   [(0.023 * cos(i * pi / 5), 0.018 * sin(i * pi / 5)) for i in range(10)], 0.031, trim)
    return [anchored_part(anchor, [blade, hilt, handle, pommel], grip,
                          (axis * length, cross * width, normal * depth / 2))]


def make_axe(name, rig, trim, wood):
    color, length, width = AXES[name]
    grip, axis, cross, normal = palm_basis(rig)
    anchor = place_on_bone(name, rig, "wrist.R", grip)
    outlines = {
        "bearded-axe": [(0, 0.18), (0.43, 0.40), (1, 0.31), (1.13, -0.29), (0.94, -0.76),
                        (0.63, -0.61), (0.51, -0.18), (0, -0.12)],
        "double-crescent-axe": [(0, 0.13), (0.52, 0.32), (0.98, 0.55), (1.12, 0.22), (1.13, -0.30),
                                (0.96, -0.58), (0.45, -0.34), (0, -0.14)],
        "broad-axe": [(0, 0.18), (0.52, 0.37), (1.05, 0.41), (1.18, 0.03), (1.07, -0.42),
                      (0.80, -0.55), (0.44, -0.21), (0, -0.10)],
        "small-hatchet": [(0, 0.23), (0.89, 0.40), (1.12, 0.04), (0.90, -0.43), (0.36, -0.22), (0, -0.14)],
    }
    shaft = plate(f"{name}-shaft", anchor, grip, cross, axis,
                  [(-0.014, -0.13), (0.016, -0.13), (0.013, length), (-0.012, length)], 0.024, wood)
    center = grip + axis * (length - 0.048)
    carrier = plate(f"{name}-socket", anchor, center, cross, axis,
                    [(-0.027, -0.038), (0.029, -0.038), (0.029, 0.035), (-0.027, 0.035)], 0.038, trim)
    steel = material(name, color)
    pieces = [shaft, carrier]
    for sign in ((1, -1) if name == "double-crescent-axe" else (1,)):
        outline = [(sign * x * width, y * width) for x, y in outlines[name]]
        if sign < 0:
            outline.reverse()
        pieces.append(plate(f"{name}-blade-{sign}", anchor, center, cross, axis, outline, 0.019, steel))
    return [anchored_part(anchor, pieces, grip, (axis * length, cross * width, normal * 0.018))]


def make_shield(name, rig, trim):
    color, width, height = SHIELDS[name]
    wrist = rig.pose.bones["wrist.L"].head
    elbow = rig.pose.bones["lowerarm01.L"].head
    origin = wrist.lerp(elbow, 0.50)
    anchor = place_on_bone(name, rig, "lowerarm01.L", origin)
    normal = Vector((0, -1, 0))
    cross = wrist - elbow
    cross.y = 0
    cross.normalize()
    axis = cross.cross(normal).normalized()
    center = origin + normal * 0.115
    outlines = {
        "round-boss-shield": [(cos(i * pi / 15), sin(i * pi / 15)) for i in range(30)],
        "kite-shield": [(-0.96, 0.57), (-0.77, 0.91), (0, 1), (0.77, 0.91), (0.96, 0.57),
                        (0.70, -0.31), (0, -1.05), (-0.70, -0.31)],
        "heater-shield": [(-1, 0.94), (1, 0.94), (0.88, 0.10), (0.62, -0.56), (0, -1.03),
                          (-0.62, -0.56), (-0.88, 0.10)],
        "pavise-shield": [(-0.95, 0.62), (-0.72, 0.93), (0.72, 0.93), (0.95, 0.62),
                          (0.98, -0.74), (0.74, -1.02), (-0.74, -1.02), (-0.98, -0.74)],
    }
    silhouette = [(x * width, y * height) for x, y in outlines[name]]
    rim = plate(f"{name}-rim", anchor, center, cross, axis, silhouette, 0.034, trim)
    board = plate(f"{name}-face", anchor, center + normal * 0.017, cross, axis,
                  [(x * 0.90, y * 0.93) for x, y in silhouette], 0.016, material(name, color))
    if name == "round-boss-shield":
        design = [(0.055 * cos(i * pi / 8), 0.055 * sin(i * pi / 8)) for i in range(16)]
    elif name == "pavise-shield":
        design = [(-0.026, -0.24), (0.026, -0.24), (0.042, 0.18), (0, 0.24), (-0.042, 0.18)]
    else:
        design = [(0, 0.099), (0.065, 0.019), (0, -0.099), (-0.065, 0.019)]
    badge = plate(f"{name}-badge", anchor, center + normal * 0.031, cross, axis, design, 0.025, trim)
    return [anchored_part(anchor, [rim, board, badge], center,
                          (axis * height, cross * width, normal * 0.043))]


def torso_shell(name, anchor, center, radii, rings, mat, exponent=1.0):
    segments = 28
    rx, ry = radii
    angles = [2 * pi * i / segments for i in range(segments)]
    perimeter = [(copysign(abs(cos(a))**exponent, cos(a)), copysign(abs(sin(a))**exponent, sin(a)))
                 for a in angles]
    vertices = [center + Vector((rx * flare * x, ry * flare * y, z))
                for z, flare in rings for x, y in perimeter]
    faces = [(row * segments + i, row * segments + (i + 1) % segments,
              (row + 1) * segments + (i + 1) % segments, (row + 1) * segments + i)
             for row in range(len(rings) - 1) for i in range(segments)]
    shell = mesh_part(name, anchor, vertices, faces, mat)
    for polygon in shell.data.polygons:
        polygon.use_smooth = True
    thickness = shell.modifiers.new("Shell thickness", "SOLIDIFY")
    thickness.thickness = 0.010
    return shell


def armor_torso_bounds(rig, body):
    shoulders = [rig.pose.bones[f"upperarm01.{side}"].head for side in "LR"]
    shoulder = shoulders[0].lerp(shoulders[1], 0.5)
    legs = [rig.pose.bones[f"upperleg01.{side}"].head for side in "LR"]
    hip = legs[0].lerp(legs[1], 0.5)
    waist = hip.z + 0.13 * (shoulder.z - hip.z)
    height = shoulder.z - waist
    evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    points = [evaluated.matrix_world @ vertex.co for vertex in evaluated.data.vertices]
    limit = abs(shoulders[0].x - shoulders[1].x) / 2
    torso = [point for point in points if waist - 0.04 < point.z < shoulder.z + 0.01 and abs(point.x) < limit * 0.98]
    low, high = min(point.y for point in torso), max(point.y for point in torso)
    center = Vector((0, (high + low) * 0.5, (waist + shoulder.z) * 0.5))
    return center, (limit, (high - low) * 0.5), height


def make_armor(name, rig, bounds, trim):
    color, clearance, outline = ARMORS[name]
    metal = material(name, color)
    center, (half_width, half_depth), height = bounds
    cross, axis, front = Vector((1, 0, 0)), Vector((0, 0, 1)), Vector((0, -1, 0))
    anchor = place_on_bone(name, rig, "spine01", center)
    rx, ry = half_width + clearance, half_depth + clearance
    rings = [(z * height, flare) for z, flare in outline]
    meshes = [torso_shell(name, anchor, center, (rx, ry), rings, metal, exponent=0.76)]
    if name in {"plate-harness", "lamellar-coat"}:
        bands = (-0.52, -0.34, -0.16, 0.02, 0.20) if name == "lamellar-coat" else (-0.37, -0.23)
        for i, fraction in enumerate(bands):
            low, high = next((a, b) for a, b in zip(outline, outline[1:]) if a[0] <= fraction <= b[0])
            flare = low[1] + (high[1] - low[1]) * (fraction - low[0]) / (high[0] - low[0])
            z = fraction * height
            meshes.append(torso_shell(f"{name}-band-{i}", anchor, center, (rx + 0.012, ry + 0.012),
                                      [(z - 0.011, flare), (z + 0.013, flare)],
                                      trim if i % 2 == 0 else metal, exponent=0.76))
    if name == "brigandine-vest":
        for i in range(3):
            for j in range(-2, 3):
                x = j * rx * 0.31
                front_y = -ry * (1 - abs(x / rx)**(2 / 0.76))**(0.76 / 2)
                point = center + Vector((x, front_y * 0.97 - 0.007, (i - 1) * height * 0.24))
                meshes.append(plate(f"{name}-stud-{i}-{j}", anchor, point, cross, axis,
                                     [(0.012 * cos(k * pi / 3), 0.012 * sin(k * pi / 3)) for k in range(6)], 0.009, trim))
    if name == "mail-hauberk":
        # A low-profile scalloped hem distinguishes the layered mail silhouette.
        hem_z, flare = rings[0]
        hem = [(hem_z - 0.012, flare * 1.04), (hem_z + 0.026, flare * 1.02)]
        meshes.append(torso_shell(f"{name}-hem", anchor, center, (rx, ry), hem, trim, exponent=0.76))
    parts = [anchored_part(anchor, meshes, center, (axis * height, cross * rx, front * ry))]
    for side in "LR":
        bone = rig.pose.bones[f"upperarm01.{side}"]
        shoulder = bone.head.lerp(bone.tail, 0.17)
        length = 0.095 if name in {"plate-harness", "mail-hauberk"} else 0.065
        radius = 0.103 if name in {"plate-harness", "lamellar-coat"} else 0.081
        mount = place_on_bone(f"{name}-shoulder-{side}", rig, bone.name, shoulder)
        shell = torso_shell(f"{name}-shoulder-{side}", mount, shoulder, (radius, radius * 0.88),
                            [(-length, 0.93), (-0.016, 1.05), (0.046, 0.88), (0.094, 0.22)],
                            trim if name == "lamellar-coat" else metal)
        parts.append(anchored_part(mount, [shell], shoulder, (axis * length, cross * radius, front * radius)))
        if name in {"plate-harness", "lamellar-coat"}:
            leg = rig.pose.bones[f"upperleg01.{side}"]
            hip = leg.head.lerp(leg.tail, 0.15)
            hip.y = center.y - ry * 0.96
            mount = place_on_bone(f"{name}-tasset-{side}", rig, leg.name, hip)
            tasset = plate(f"{name}-tasset-{side}", mount, hip, cross, axis,
                           [(-0.067, 0.05), (0.067, 0.05), (0.085, -0.082), (0.051, -0.13),
                            (-0.065, -0.13), (-0.082, -0.083)], 0.025, metal)
            parts.append(anchored_part(mount, [tasset], hip, (axis * 0.13, cross * 0.085, front * 0.022)))
    return parts


def make_collection(rig, body):
    trim = material("Brass trim", (0.57, 0.39, 0.16))
    wood = material("Dark wood and leather", (0.18, 0.086, 0.041))
    bounds = armor_torso_bounds(rig, body)
    pieces = {}
    for category, designs, make in (("sword", SWORDS, lambda name: make_sword(name, rig, trim, wood)),
                                    ("axe", AXES, lambda name: make_axe(name, rig, trim, wood)),
                                    ("shield", SHIELDS, lambda name: make_shield(name, rig, trim)),
                                    ("armor", ARMORS, lambda name: make_armor(name, rig, bounds, trim))):
        for name in designs:
            pieces[name] = (category, make(name))
    return pieces
