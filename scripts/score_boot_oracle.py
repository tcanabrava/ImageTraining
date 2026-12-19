"""Separate pose, one-view transfer and shell errors on replayed MakeHuman boots."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
import subprocess
from multiprocessing import get_context
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

import boot_visibility
from boot_overlap import near_profile, reference_parts
from foot_refinement import refine_clip
from garment_skeleton import rig
from leg_identity import link_legs
from leg_shading import visible_side
from leg_track import rasterizer
from moving_legs import estimate
from project_boot_clip import tile
from project_boot_turn import build_body
from project_moving_boots import layers
from score_boot_turn import inputs
from review_leg_shading import spans
from score_garment_skeleton import read
from score_leg_identity import side_scores
from score_moving_legs import render
from turn_boot import blend, fit_shell, surface, transfer_frames, transport
from turn_pose import oriented_legs, rotations, solve

REPLAYS = ("hop", "planted", "push", "shadow")
STUDIES = (*REPLAYS, "bank")
REPORTS = Path("docs/benchmarks")


def alpha(images):
    return np.stack([np.asarray(im)[..., 3] for im in images])


def reference(root, ref, styles):
    template = dict(np.load(root / "template.npz"))
    draw = rasterizer(root / "leg.so")
    q = rig(read(ref / "joints.json"), 96)
    arts = {s: tile(ref / (s + ".png")) for s in styles}
    for art in arts.values():
        art[..., :3] = art[..., 3:]
    return template, draw, q, arts


def freeze(job):
    """Fit the existing model without access to target landmarks or garment geometry."""
    root, body, view, refs, _, targets, styles = job
    ref = refs[0]
    template, draw, q, arts = reference(root, ref, styles)
    source = tile(ref / "base.png")[..., 3]
    yaw, frames = solve(template, dict(np.load(root / "body.npz")), draw, q, source, targets)
    if not yaw.any():
        raise ValueError(f"Expected turning clip {body}/{view}")
    frames = refine_clip(frames, targets)
    points = np.stack([f[-1] for f in frames])
    moving = estimate(template, draw, q, source, targets)["refined"]
    out = transfer_frames(template, draw, q, frames, arts)
    frozen = dict(
        yaw=yaw,
        points=points,
        guarded=link_legs(points, guard_ends=True)[0],
        moving=moving,
        angles=np.stack([f[2] for f in frames]),
        delta=np.stack([f[1] for f in frames]),
    )
    for style, art in arts.items():
        a = list(layers(art, q, moving))
        b = out[style]["combined"]
        frozen["moving_" + style] = alpha(a)
        frozen["surface_" + style] = alpha(b)
        frozen["base_" + style] = alpha([blend(u, v) for u, v in zip(a, b, strict=True)])
    np.savez(root / f"frozen-{body}-{view}.npz", **frozen)
    print("Frozen", root.name, body, view, flush=True)


def jobs(root):
    return [(root, *j) for j in inputs(root, root)]


def run(root, worker):
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        return list(pool.map(worker, jobs(root)))


def byte(x):
    return np.floor(np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def mix(moving, surface_alpha):
    """The CLI's premultiplied blend, restricted to alpha."""
    return byte(0.4 * (moving / 255.0) + 0.6 * (surface_alpha / 255.0))


def attachment(leg):
    """Distribute the three skinning weights over the four endpoints."""
    weights = np.zeros((len(leg.xyz), 4))
    for j, bone in enumerate(np.diff(leg.rest, axis=0)):
        t = np.clip((leg.xyz - leg.rest[j]) @ bone / (bone @ bone), 0, 1)
        weights[:, j] += (1 - t) * leg.weights[:, j]
        weights[:, j + 1] += t * leg.weights[:, j]
    return weights


def frames(template, draw, q, yaw, angles, delta=None):
    """Project the original leg model before applying any oracle correction."""
    result = []
    for i, (p, a) in enumerate(zip(rotations(template, q, yaw), angles, strict=True)):
        legs = oriented_legs(template, draw, q, p)
        joints = np.stack([leg.project(u[None])[1][0] for leg, u in zip(legs, a)], axis=1).reshape(8, 2)
        shift = delta[i] if delta is not None else np.zeros(2)
        result.append((legs, shift, a, joints + shift))
    return result


def shells(meshes, poses, weights, truth=None):
    """Move the shell vertices with the joint corrections, retaining off-axis shape."""
    for i, (legs, delta, angles, joints) in enumerate(poses):
        pair = []
        for j, leg in enumerate(legs):
            xy, mask = surface(leg, meshes[j], angles[j], delta)
            if truth is not None:
                residual = truth[i, 8 + j : 16 : 2] - joints[j::2]
                xy = xy + weights[j] @ residual
                mask = leg.draw(xy[None], meshes[j][1], 3)[0]
            pair.append((xy, mask))
        yield pair


def actual_mesh(draw, meshes, geometry, style):
    for frame in geometry:
        xy = frame[style]
        yield [(xy, draw(xy[None], faces, 3)[0]) for _, faces in meshes]


def compare_surface(parts, meshes, neutral, sequence, profile):
    """Compare the same shell rasterized directly and used for inverse texture flow."""
    flow, coverage = [], []
    for pair in sequence:
        mapped = [
            transport(parts[i], meshes[i], neutral[i], xy, mask, 0.25 if profile else 0)
            for i, (xy, mask) in enumerate(pair)
        ]
        flow.append(byte(np.maximum(mapped[0][..., 3], mapped[1][..., 3])))
        coverage.append(byte(np.maximum(pair[0][1], pair[1][1])))
    return np.stack(flow), np.stack(coverage)


def oracle(job):
    root, body, view, refs, dest, _, styles = job
    ref = refs[0]
    frozen = dict(np.load(root / f"frozen-{body}-{view}.npz"))
    template, draw, q, arts = reference(root, ref, styles)
    rest = oriented_legs(template, draw, q, rotations(template, q, [0])[0])
    weights = [attachment(leg) for leg in rest]
    predicted = frames(template, draw, q, frozen["yaw"], frozen["angles"], frozen["delta"])
    np.testing.assert_allclose([f[-1] for f in predicted], frozen["points"][:, 8:16], atol=1e-8, rtol=0)
    truth = np.stack([rig(read(d / "joints.json"), 96) for d in dest])
    poses = read(root / "poses.json")["poses"]
    controls = np.array([poses[d.parent.name][:14] for d in dest], float)
    angles = controls[:, 3:11].reshape(-1, 4, 2).transpose(0, 2, 1)
    known = frames(template, draw, q, controls[:, 13], angles)
    residual = truth[:, 8:16] - np.stack([f[-1] for f in known])
    out = dict(residual=np.linalg.norm(residual - residual[:, :2].mean(1, keepdims=True), axis=-1))
    neutral = dict(np.load(ref / "geometry.npz"))
    geometry = [dict(np.load(d / "geometry.npz")) for d in dest]
    profile = near_profile(q)
    for style, art in arts.items():
        moving = frozen["moving_" + style]
        exact = alpha(layers(art, q, truth))
        parts = reference_parts(art, q)
        meshes, source = fit_shell(rest, art[..., 3])

        def project(sequence, targets):
            return compare_surface(parts, meshes, source, shells(meshes, sequence, weights, targets), profile)

        fitted, raw = project(predicted, None)
        np.testing.assert_array_equal(fitted, frozen["surface_" + style])
        np.testing.assert_array_equal(mix(moving, fitted), frozen["base_" + style])
        corrected, _ = project(predicted, truth)
        rigged, rig_mask = project(known, truth)
        real = [(None, neutral[style + str(i)]) for i in range(2)]
        exact_flow, exact_mask = compare_surface(
            parts, real, [neutral[style]] * 2, actual_mesh(draw, real, geometry, style), profile
        )
        results = dict(
            moving=moving,
            surface=fitted,
            base=mix(moving, fitted),
            joint_warp=exact,
            joint_only=mix(exact, fitted),
            anchored_surface=corrected,
            anchored=mix(exact, corrected),
            rig_surface=rigged,
            rig=mix(exact, rigged),
            mesh_flow=exact_flow,
            mesh=mix(exact, exact_flow),
            fitted_mask=raw,
            rig_mask=rig_mask,
            mesh_mask=exact_mask,
        )
        for k, v in results.items():
            out[k + "_" + style] = v
    np.savez(root / f"oracle-{body}-{view}.npz", **out)
    print("Projected", root.name, body, view, flush=True)


def isolated(root):
    """Repeat the same poses in Blender and hide only the body from the camera."""
    proc = subprocess.run(
        [
            "blender",
            "-b",
            "--factory-startup",
            "-t",
            "4",
            "--python-exit-code",
            "1",
            "--python",
            "scripts/render_moving_legs.py",
            "--",
            "--isolated",
            root,
        ],
        env=dict(
            os.environ, BLENDER_USER_RESOURCES=str(root / "profile"), ALSOFT_DRIVERS="null", TMPDIR=str(root)
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode:
        raise RuntimeError(proc.stdout[-2000:])
    print("Isolated", root.name, flush=True)


def visibility(job):
    """Additional controls using estimated poses and neutral art only."""
    root, body, view, refs, _, _, styles = job
    frozen = dict(np.load(root / f"frozen-{body}-{view}.npz"))
    template, draw, q, arts = reference(root, refs[0], styles)
    rest = oriented_legs(template, draw, q, rotations(template, q, [0])[0])
    predicted = frames(template, draw, q, frozen["yaw"], frozen["angles"], frozen["delta"])
    paint = boot_visibility.painter(root / "depth.so")

    def boots_only(chunks):
        return paint([chunk for chunk in chunks if chunk[2]])

    out = {}
    for s, art in arts.items():
        masks = boot_visibility.coverage(rest, predicted, art[..., 3], paint, controls=True)
        for key, cover in masks.items():
            out[key + "_" + s] = byte(cover)
        # Cross visibility and longitudinal search using the same rasterizer, fit and mix.
        alone = boot_visibility.coverage(rest, predicted, art[..., 3], boots_only, controls=True)
        for key, cover in (
            ("shell_blend", alone["depth_fit"]),
            ("shift_blend", alone["depth_shift"]),
            ("depth_blend", masks["depth_fit"]),
            ("hybrid", masks["depth_shift"]),
        ):
            out[key + "_" + s] = byte(0.5 * (cover + frozen["base_" + s] / 255.0))
    np.savez(root / f"visible-{body}-{view}.npz", **out)
    print("Depth", root.name, body, view, flush=True)


def depth_test(root):
    boot_visibility.build(root)
    run(root, visibility)


METHODS = (
    "base",
    "moving",
    "joint_warp",
    "surface",
    "joint_only",
    "anchored_surface",
    "anchored",
    "rig_surface",
    "rig",
    "mesh_flow",
    "mesh",
    "fitted_mask",
    "rig_mask",
    "mesh_mask",
    "depth",
    "depth_fit",
    "depth_shift",
    "hybrid",
    "shell_blend",
    "shift_blend",
    "depth_blend",
    "isolated",
)
TRACKS = ("base", "anchored", "rig", "hybrid")


def compare(pred, target, isolated_mask):
    spill = pred & ~target
    return dict(
        iou=float((pred & target).sum() / (pred | target).sum()),
        isolated_iou=float((pred & isolated_mask).sum() / (pred | isolated_mask).sum()),
        hidden=int((spill & isolated_mask).sum()),
        outside=int((spill & ~isolated_mask).sum()),
        missed=int((target & ~pred).sum()),
    )


def evaluate(job):
    root, body, view, refs, dest, _, styles = job
    name = f"{root.name}/{body}/{view}"
    frozen = dict(np.load(root / f"frozen-{body}-{view}.npz"))
    data = dict(np.load(root / f"oracle-{body}-{view}.npz"))
    data.update(dict(np.load(root / f"visible-{body}-{view}.npz")))
    stamp = sha256()
    for source in (frozen, data):
        for key in sorted(source):
            stamp.update(source[key].tobytes())
    profile = bool(near_profile(rig(read(refs[0] / "joints.json"), 96)))
    rows = []
    review = []
    for i, d in enumerate(dest):
        truth = rig(read(d / "joints.json"), 96)
        points = frozen["guarded"][i]
        foot = float(np.linalg.norm((points - truth)[12:16], axis=1).mean())
        for s in styles:
            with Image.open(d / (s + ".png")) as im:
                image = np.asarray(im.convert("RGBA"))
            actual = np.where(image[..., 3] < 128, 0, np.where(image[..., 0] > image[..., 2], 1, 2))
            target = actual > 0
            alone = tile(d / f"isolated-{s}.png")[..., 3] >= 0.5
            values = {k: data[k + "_" + s][i] for k in METHODS if k != "isolated"}
            masks = {k: v >= 128 for k, v in values.items()}
            masks["isolated"] = alone
            scores = {k: compare(v, target, alone) for k, v in masks.items()}
            sides = {}
            for k in (*TRACKS, "relabel"):
                a = values["base" if k == "relabel" else k]
                p = points if k in ("base", "hybrid") else truth
                sides[k] = side_scores(visible_side(a, p), actual)["iou"]
            case = f"{name}/{d.parent.name}/{s}"
            rows.append(
                dict(
                    case=case,
                    clip=name,
                    profile=profile,
                    style=s,
                    foot=foot,
                    scores=scores,
                    sides=sides,
                    projection_error=float(data["residual"][i].max()),
                )
            )
            review.append(
                dict(
                    case=case,
                    foot=round(foot, 3),
                    target=spans(target),
                    **{
                        k: spans(masks[k])
                        for k in ("base", "anchored", "rig", "mesh_mask", "isolated", "hybrid")
                    },
                )
            )
    return rows, review, stamp.hexdigest()


def summarize(rows, methods=METHODS):
    def mean(x):
        return float(np.mean(x))

    scores = {}
    clips = sorted({row["clip"] for row in rows})
    for k in methods:
        scores[k] = {m: mean([r["scores"][k][m] for r in rows]) for m in rows[0]["scores"][k]}
        delta = np.array([r["scores"][k]["iou"] - r["scores"]["base"]["iou"] for r in rows])
        gains = np.array([delta[[r["clip"] == c for r in rows]].mean() for c in clips])
        scores[k].update(
            better_layers=int((delta > 0).sum()),
            worse_layers=int((delta < 0).sum()),
            better_clips=int((gains > 0).sum()),
            worse_clips=int((gains < 0).sum()),
        )
    return dict(
        layers=len(rows),
        clips=len(clips),
        foot=mean([r["foot"] for r in rows]),
        max_projection_error=max(r["projection_error"] for r in rows),
        scores=scores,
        side_iou={k: mean([r["sides"][k] for r in rows]) for k in rows[0]["sides"]},
    )


def collect(root):
    results = run(root, evaluate)
    rows = [r for part, _, _ in results for r in part]
    items = [r for _, review, _ in results for r in review]
    digest = sha256("".join(stamp for _, _, stamp in results).encode()).hexdigest()
    stats = summarize(rows)
    if root.name not in REPLAYS:
        return rows, items, dict(**stats, sha256=digest)
    previous = read(REPORTS / "foot-refinement.json")["studies"][root.name]
    baseline = previous["scores"]["beam"]
    if stats["layers"] != previous["layers"]:
        raise ValueError(f"Different layer count on {root.name}")
    np.testing.assert_allclose(
        [stats["foot"], stats["scores"]["base"]["iou"], stats["side_iou"]["base"]],
        [baseline["foot"], baseline["pair_iou"], baseline["side_iou"]],
        atol=1e-10,
        rtol=0,
    )
    return rows, items, dict(**stats, sha256=digest)


def report(results):
    studies = {k: value[2] for k, value in results.items()}
    for key, names in (("grounded", ("planted", "push")), ("replays", REPLAYS), ("all", tuple(results))):
        rows = [r for name in names for r in results[name][0]]
        studies[key] = summarize(rows)
    rows = [r for result in results.values() for r in result[0]]
    focus = ("base", "anchored", "rig", "mesh", "mesh_mask", "hybrid")
    groups = {
        s: summarize([r for r in rows if r["style"] == s], focus) for s in sorted({r["style"] for r in rows})
    }
    for v in (False, True):
        groups["profile" if v else "other_views"] = summarize([r for r in rows if r["profile"] == v], focus)
    changes = {}
    for k in ("anchored", "rig", "hybrid"):
        delta = [r["scores"][k]["iou"] - r["scores"]["base"]["iou"] for r in rows]
        changes[k] = {
            label: dict(case=rows[i]["case"], delta=delta[i])
            for label, i in (("best", np.argmax(delta)), ("worst", np.argmin(delta)))
        }
    return dict(studies=studies, groups=groups, changes=changes)


def write(results):
    data = report(results)
    (REPORTS / "boot-oracle.json").write_text(json.dumps(data, indent=2) + "\n")
    output = Path("runs/boot-oracle/review.html")
    output.parent.mkdir(exist_ok=True, parents=True)
    items = [item for _, review, _ in results.values() for item in review]
    page = Path("scripts/boot_oracle.html").read_text()
    output.write_text(
        page.replace("PAYLOAD", json.dumps(items, separators=(",", ":")).replace("<", "\\u003c"))
    )
    print(output)


if __name__ == "__main__":
    results = {}
    for name in STUDIES:
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / name
            root.mkdir()
            render(root, Path(f"configs/blender-turn-{name}.json"), export_geometry=True)
            build_body(root)
            run(root, freeze)
            depth_test(root)
            run(root, oracle)
            isolated(root)
            results[name] = collect(root)
    write(results)
