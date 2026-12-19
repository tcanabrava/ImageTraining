"""Cross the neutral mesh, camera, rotations and ankle placement on rigid boots only."""

from itertools import product
from math import comb
from pathlib import Path
import json
import tempfile

import numpy as np
from PIL import Image

import boot_solids
import boot_visibility
from leg_shading import visible_side
from project_boot_turn import build_body
from review_leg_shading import spans
from score_boot_binding import MOTIONS, STYLES
from score_boot_oracle import REPORTS, byte, freeze, jobs, run
from score_boot_shape import setup
from score_garment_skeleton import read
from score_leg_identity import side_scores
from score_moving_legs import render

FACTORS = ("mesh", "camera", "rotation", "ankle")
CASES = list(product((False, True), repeat=len(FACTORS)))
METRICS = ("pair", "side", "missed", "extra", "direct")


def key(case):
    return "+".join(k for k, enabled in zip(FACTORS, case, strict=True) if enabled) or "estimated"


def projection(p):
    return np.vstack((p, np.cross(*p) / np.linalg.norm(p[0])))


def local_mesh(neutral, style):
    """Recover rigid parts in ankle coordinates. Reject triangles spanning two bones."""
    ids = neutral[style + "_bone"]
    vertices = neutral[style + "_rest"]
    faces = np.vstack([neutral[style + str(i)] for i in range(2)])
    if not (ids[faces] == ids[faces[:, :1]]).all() or set(ids) != set(range(4)):
        raise ValueError("Expected independent left/right shin and foot components")
    offsets = vertices - neutral["ankles"][ids // 2]
    return offsets, ids, faces


def exact_ankles(frame):
    # The foot and shin rotate around their shared ankle.
    bones = frame["bones"][1::2]
    xyz = np.einsum("bij,bj->bi", bones[:, :3, :3], frame["ankles"]) + bones[:, :3, 3]
    return xyz @ frame["camera"][:, :3].T + frame["camera"][:, 3]


def intervention(pose, camera, frame, use_camera, use_rotation, use_ankle):
    """Keep local pose, camera and ankle translation independently exchangeable."""
    bare, parts = pose
    view = frame["camera"][:, :3] if use_camera else camera
    estimated = np.stack([part[0] for part in parts])
    anchors = estimated.copy()
    if use_ankle:
        anchors = exact_ankles(frame)
        # Only relative depth matters. Shift each occluding leg with its ankle.
        anchors[:, 2] += estimated[:, 2].mean() - anchors[:, 2].mean()
        bare = [
            (xyz + shift, faces, 0) for (xyz, faces, _), shift in zip(bare, anchors - estimated, strict=True)
        ]
    transforms = np.stack([part[1:] for part in parts]).reshape(4, 3, 3)
    if use_rotation:
        transforms = frame["bones"][:, :3, :3].transpose(0, 2, 1) @ view.T
    elif use_camera:
        transforms = transforms @ np.linalg.inv(camera.T) @ view.T
    return bare, [(a, *t) for a, t in zip(anchors, transforms.reshape(2, 2, 3, 3), strict=True)]


def project_mesh(mesh, pose):
    offsets, ids, _ = mesh
    parts = pose[1]
    result = np.empty_like(offsets, dtype=float)
    for i, (ankle, shin, foot) in enumerate(parts):
        for j, matrix in enumerate((shin, foot)):
            select = ids == 2 * i + j
            result[select] = offsets[select] @ matrix + ankle
    return result


def error_summary(camera, view, poses, truth):
    def orientation(p):
        return np.degrees([np.arctan2(p[0, 1], p[0, 0]), np.arctan2(-p[2, 2], np.linalg.norm(p[2, :2]))])

    delta = np.abs(orientation(camera) - orientation(view))
    anchors = np.array([[p[0] for p in pose[1]] for pose in poses])
    actual = np.stack([exact_ankles(t) for t in truth])
    return dict(
        azimuth_deg=float(delta[0]),
        elevation_deg=float(delta[1]),
        scale_percent=float(100 * abs(np.linalg.norm(camera[0]) / np.linalg.norm(view[0]) - 1)),
        ankle_px=float(np.linalg.norm(anchors[:, :, :2] - actual[:, :, :2], axis=2).mean()),
    )


def measure(mask, actual, points, direct):
    labeled = visible_side(mask, points)
    metrics = side_scores(labeled, actual)
    a, b = actual > 0, labeled > 0
    return [
        metrics["pair_iou"],
        metrics["iou"],
        int((a & ~b).sum()),
        int((~a & b).sum()),
        (a & direct).sum() / max(1, (a | direct).sum()),
    ]


def evaluate(job):
    root, body, view, refs, dest, _, styles = job
    frozen, arts, rest, path, paint, _ = setup(job)
    camera = projection(rest[0].proj)
    poses = [boot_solids.bodies(l, a, d) for l, d, a, _ in path]
    neutral = dict(np.load(refs[0] / "geometry.npz"))
    truth = [dict(np.load(folder / "geometry.npz")) for folder in dest]
    variants = {
        f: [intervention(pose, camera, t, *f) for pose, t in zip(poses, truth, strict=True)]
        for f in product((False, True), repeat=3)
    }
    errors = error_summary(camera, neutral["camera"][:, :3], poses, truth)
    rows = []
    for style in styles:
        params, _ = boot_solids.fit(rest, arts[style][..., 3], paint)
        mesh = local_mesh(neutral, style)
        base = frozen["base_" + style] / 255.0
        for i, folder in enumerate(dest):
            with Image.open(folder / (style + ".png")) as im:
                rgba = np.array(im.convert("RGBA"))
            actual = np.where(rgba[..., 3] < 128, 0, np.where(rgba[..., 0] > rgba[..., 2], 1, 2))
            predicted = {}
            for case in CASES:
                pose = variants[case[1:]][i]
                if case[0]:
                    xyz = project_mesh(mesh, pose)
                    if all(case):
                        residual = float(np.max(np.abs(xyz[:, :2] - truth[i][style])))
                        if residual > 0.001:
                            raise ValueError(f"{style} failed Blender vertex check by {residual} px")
                    coverage = paint(pose[0] + [(xyz, mesh[2], 1)])
                else:
                    coverage = boot_solids.cover(rest, pose, params, paint)
                predicted[key(case)] = coverage
            masks = {k: byte((base[i] + m) / 2) for k, m in predicted.items()}
            scores = {
                k: measure(mask, actual, frozen["guarded"][i], predicted[k] >= 0.5)
                for k, mask in masks.items()
            }
            rows.append(
                dict(
                    clip=f"{root.name}/{body}/{view}",
                    style=style,
                    frame=folder.parent.name,
                    scores=scores,
                    residual=residual,
                )
            )
    return rows, errors


def contributions(table):
    """Average each intervention's marginal effect over all orders of replacement."""
    result = {}
    for i, name in enumerate(FACTORS):
        gain = 0
        for case in CASES:
            if case[i]:
                continue
            other = case[:i] + (True,) + case[i + 1 :]
            gain += (table[key(other)] - table[key(case)]) / (
                len(FACTORS) * comb(len(FACTORS) - 1, sum(case))
            )
        result[name] = gain
    return result


def summarize(rows):
    methods = {}
    for k in rows[0]["scores"]:
        values = np.array([r["scores"][k] for r in rows])
        delta = values[:, 0] - np.array([r["scores"]["estimated"][0] for r in rows])
        methods[k] = dict(
            zip(METRICS, values.mean(0).tolist(), strict=True),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
        )
    result = dict(layers=len(rows), scores=methods, max_vertex_error=max(r["residual"] for r in rows))
    for metric in ("pair", "direct"):
        result[metric + "_contributions"] = contributions({k: v[metric] for k, v in methods.items()})
    return result


def report(results):
    rows = [r for group, _ in results for r in group]
    errors = [e for _, e in results]
    old = read(REPORTS / "boot-binding.json")
    groups = {}
    for motion in MOTIONS:
        subset = [r for r in rows if r["clip"].startswith(motion + "/")]
        groups[motion] = summarize(subset)
        np.testing.assert_allclose(
            groups[motion]["scores"]["estimated"]["pair"],
            old["motions"][motion]["pair_by_binding"]["rigid"]["rigid"],
            atol=1e-10,
            rtol=0,
        )
    return dict(
        total=summarize(rows),
        motions=groups,
        designs={s: summarize([r for r in rows if r["style"] == "boots-" + s]) for s in STYLES},
        mean_error={k: float(np.mean([e[k] for e in errors])) for k in errors[0]},
    )


def estimate(job):
    """No posed equipment, Blender transforms or garment IDs enter the fitting objective."""
    import boot_joint
    from project_boot_clip import tile

    root, body, view, refs, _, targets, styles = job
    frozen, arts, rest, path, paint, _ = setup(job)
    source = tile(refs[0] / "base.png")[..., 3]
    out = {}
    for s, art in arts.items():
        masks = boot_joint.coverage(
            rest, path, art[..., 3], paint, source=source, targets=targets, controls=True
        )
        out[s + "solid"] = masks.pop("decision")["chosen"] == "solid"
        out.update({s + k: v for k, v in masks.items()})
    np.savez(root / f"joint-{body}-{view}.npz", **out)
    print("Estimated", root.name, body, view, flush=True)


AUTOMATIC = ("previous", "original", "dimensions", "view_fit", "pose_fit", "fixed", "joint", "selected")


def transition_error(previous, current):
    """L1 distance between the predicted and true signed changes in pixel occupancy."""
    return int(np.abs(current - previous).sum())


def practical(job):
    root, body, view, refs, dest, _, styles = job
    data = dict(np.load(root / f"joint-{body}-{view}.npz"))
    frozen = dict(np.load(root / f"frozen-{body}-{view}.npz"))
    rows = []
    for s in styles:
        last = {}
        for i, folder in enumerate(dest):
            with Image.open(folder / (s + ".png")) as im:
                rgba = np.array(im.convert("RGBA"))
            actual = np.where(rgba[..., 3] < 128, 0, np.where(rgba[..., 0] > rgba[..., 2], 1, 2))
            base = frozen["base_" + s][i] / 255.0
            values = {}
            transitions = {}
            images = {"target": spans(actual)}
            for k in AUTOMATIC:
                m = data[s + k][i]
                mask = byte((base + m) / 2)
                values[k] = measure(mask, actual, frozen["guarded"][i], m >= 0.5)
                residual = (mask >= 128).astype(np.int8) - (actual > 0)
                if i:
                    transitions[k] = transition_error(last[k], residual)
                last[k] = residual
                if k in ("previous", "dimensions", "pose_fit", "selected"):
                    images[k] = spans((mask >= 128).astype(int))
            rows.append(
                dict(
                    clip=f"{root.name}/{body}/{view}",
                    style=s,
                    frame=folder.parent.name,
                    scores=values,
                    transitions=transitions,
                    solid=bool(data[s + "solid"]),
                    images=images,
                    correction=data[s + "correction"],
                )
            )
    return rows


def summary_auto(rows):
    methods = {}
    refs = {(r["clip"], r["style"]) for r in rows}
    for k in AUTOMATIC:
        stats = np.array([r["scores"][k] for r in rows])
        delta = stats[:, 0] - np.array([r["scores"]["previous"][0] for r in rows])
        methods[k] = dict(
            zip(METRICS, stats.mean(0).tolist(), strict=True),
            transition_error=float(np.mean([r["transitions"][k] for r in rows if r["transitions"]])),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
        )
    adjustments = np.mean([abs(r["correction"]) for r in rows], 0)
    return dict(
        layers=len(rows),
        transitions=sum(bool(r["transitions"]) for r in rows),
        references=len(refs),
        solid_choices=len({(r["clip"], r["style"]) for r in rows if r["solid"]}),
        mean_abs_view_change=adjustments.tolist(),
        scores=methods,
    )


def write(results, automatic):
    stats = report(results)
    prior = [r for group, _ in results for r in group]
    replay = [r for r in automatic if not r["clip"].startswith("lunge/")]
    # Verify the baselines frame by frame across independent fitting and scoring paths.
    for a, b in zip(prior, replay, strict=True):
        assert (a["clip"], a["style"], a["frame"]) == (b["clip"], b["style"], b["frame"])
        np.testing.assert_array_equal(a["scores"]["estimated"], b["scores"]["original"])
    fresh = [r for r in automatic if r["clip"].startswith("lunge/")]
    stats["automatic"] = dict(
        replay=summary_auto(replay),
        lunge=summary_auto(fresh),
        motions={m: summary_auto([r for r in replay if r["clip"].startswith(m + "/")]) for m in MOTIONS},
        lunge_designs={
            s: summary_auto([r for r in fresh if r["style"] == s])
            for s in sorted({r["style"] for r in fresh})
        },
        lunge_views={
            c: summary_auto([r for r in fresh if r["clip"] == c]) for c in sorted({r["clip"] for r in fresh})
        },
    )
    (REPORTS / "boot-projection.json").write_text(json.dumps(stats, indent=2) + "\n")
    items = [dict(case=f"{r['clip']}/{r['style']}", frame=r["frame"], **r["images"]) for r in automatic]
    output = Path("runs/boot-projection/review.html")
    output.parent.mkdir(exist_ok=True, parents=True)
    page = Path("scripts/boot_projection.html").read_text()
    output.write_text(
        page.replace("PAYLOAD", json.dumps(items, separators=(",", ":")).replace("<", "\\u003c"))
    )
    print(output)


if __name__ == "__main__":
    results = []
    automatic = []
    for motion in (*MOTIONS, "lunge"):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / motion
            root.mkdir()
            styles = (*STYLES, "rider") if motion == "lunge" else STYLES
            render(
                root,
                Path(f"configs/blender-turn-{motion}.json"),
                lofts=styles,
                bindings=("rigid",),
                export_geometry=motion != "lunge",
            )
            build_body(root)
            boot_visibility.build(root)
            run(root, freeze)
            run(root, estimate)
            if motion != "lunge":
                results.extend(run(root, evaluate))
            for job in jobs(root):
                automatic.extend(practical(job))
    write(results, automatic)
