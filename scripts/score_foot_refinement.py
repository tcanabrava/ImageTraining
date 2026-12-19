"""Evaluate competitive leg refinement on turning clips and paired Blender controls."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

import review_leg_shading

from foot_refinement import apply_angles, candidates, grid, masks, select, sole_offsets
from garment_skeleton import rig
from leg_identity import link_legs
from leg_shading import visible_side
from leg_track import rasterizer
from moving_legs import estimate
from project_boot_clip import tile
from project_boot_turn import build_body
from project_moving_boots import layers
from score_boot_turn import inputs
from score_garment_skeleton import read
from score_leg_identity import side_scores, summary
from score_moving_legs import render
from turn_boot import blend, transfer_frames
from turn_pose import solve

REPLAY = ("glare", "shadow")
TEST = ("planted", "push")
CONFIRM = "hop"
METHODS = ("turn", "pitch", "fine", "independent", "beam", "ground", "retry", "linked")
REPORTS = Path("docs/benchmarks")


def local(frame, target, steps):
    """Refine the old result only. Shortlist against the other leg in its current pose."""
    legs, delta, angles, points = frame
    start = int(points[8, 1] + 8)
    y = target[start:].astype(np.float32)
    center = len(steps) // 2
    options = angles[:, None] + steps
    bank = [masks(leg, delta, opts, start, 3) for leg, opts in zip(legs, options)]
    keep = []
    for side in range(2):
        errors = ((np.maximum(bank[side], bank[1 - side][center]) - y) ** 2).sum((1, 2))
        keep.append(np.unique(np.r_[center, errors.argsort()[:20]]))
    a, b = keep
    errors = ((np.maximum(bank[0][a, None], bank[1][b][None]) - y) ** 2).sum((2, 3))
    i, j = np.unravel_index(errors.argmin(), errors.shape)
    return np.stack((options[0, a[i]], options[1, b[j]]))


def search(frames, targets):
    pitch = np.column_stack([np.zeros((17, 2)), np.arange(-24, 25, 3), np.zeros(17)])
    fine = grid([1.5, 2, 3, 1])
    pairs = list(zip(frames, targets, strict=True))
    angles, costs = [np.stack(g) for g in zip(*(candidates(f, y) for f, y in pairs))]
    return dict(
        A=angles,
        S=costs,
        pitch=np.stack([local(f, y, pitch) for f, y in pairs]),
        fine=np.stack([local(f, y, fine) for f, y in pairs]),
    )


def retry_path(frames, targets, data):
    """Post-hoc probe. Reopen high residual frames using adjacent selected poses."""
    angles, costs = data["A"].copy(), data["S"].copy()
    path = select(angles, costs)
    peaks = np.flatnonzero(costs[:, 0] > 1.5 * np.median(costs[:, 0]))
    for i in peaks:
        window = path[max(i - 1, 0) : i + 2]
        a, s = candidates(frames[i], targets[i], window)
        both = np.concatenate((costs[i], s))
        keep = both.argsort()[:24]
        angles[i] = np.concatenate((angles[i], a))[keep]
        costs[i] = both[keep]
    return apply_angles(frames, select(angles, costs))


def alternatives(frames, data):
    angles, costs = data["A"], data["S"]
    heights = np.stack([sole_offsets(f, a) for f, a in zip(frames, angles, strict=True)])
    return dict(
        turn=frames,
        **{
            k: apply_angles(frames, path)
            for k, path in dict(
                pitch=data["pitch"],
                fine=data["fine"],
                independent=select(angles, costs, 0),
                beam=select(angles, costs),
                ground=select(angles, costs + heights.min(2) ** 2),
            ).items()
        },
    )


def project(template, draw, q, ref, styles, original, variants):
    arts = {s: tile(ref / (s + ".png")) for s in styles}
    for art in arts.values():
        art[..., :3] = art[..., 3:]
    old = {s: list(layers(art, q, original)) for s, art in arts.items()}
    result = {}
    for key, frames in variants.items():
        poses = np.stack([f[-1] for f in frames])
        corrected = link_legs(poses, guard_ends=True)[0]
        result[key] = corrected
        out = transfer_frames(template, draw, q, frames, arts)
        for style in styles:
            alpha = [
                np.asarray(blend(a, b))[..., 3]
                for a, b in zip(old[style], out[style]["combined"], strict=True)
            ]
            result[key + style] = np.stack(
                [visible_side(a, p) for a, p in zip(alpha, corrected, strict=True)]
            )
    return result


def fit(job):
    root, body, view, refs, _, targets, styles = job
    ref = refs[0]
    q = rig(read(ref / "joints.json"), 96)
    source = tile(ref / "base.png")[..., 3]
    template = dict(np.load(root / "template.npz"))
    mesh = dict(np.load(root / "body.npz"))
    draw = rasterizer(root / "leg.so")
    _, frames = solve(template, mesh, draw, q, source, targets)
    if not frames:
        raise ValueError(f"Expected a turning clip: {body}/{view}")
    original = estimate(template, draw, q, source, targets)["refined"]
    search_data = search(frames, targets)
    variants = alternatives(frames, search_data)
    variants["retry"] = retry_path(frames, targets, search_data)
    data = project(template, draw, q, ref, styles, original, variants)
    # Change only endpoint assignment. Reuse exactly the same foreground.
    poses = np.stack([f[-1] for f in variants["beam"]])
    linked = link_legs(poses)[0]
    data["linked"] = linked
    for style in styles:
        data["linked" + style] = np.stack(
            [
                visible_side((a > 0).astype(np.uint8) * 255, p)
                for a, p in zip(data["beam" + style], linked, strict=True)
            ]
        )
    np.savez(root / f"results-{body}-{view}.npz", **data)
    print("Predicted", root.name, body, view, flush=True)


def sole_check(root):
    proc = subprocess.run(
        [
            "blender",
            "-b",
            "--factory-startup",
            "-t",
            "2",
            "--python-exit-code",
            "1",
            "--python",
            "scripts/sole_height.py",
            "--",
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


def curl_probe(root):
    changes = {name: [] for name in ("curl", "extend", "ankle")}
    for _, _, _, dest, _, styles in inputs(root, root):
        poses = {p.parent.name: p for p in dest}
        rest = poses["rest"]
        for key, rows in changes.items():
            trial = poses[key]
            diff = rig(read(trial / "joints.json"), 96) - rig(read(rest / "joints.json"), 96)
            error = np.linalg.norm(diff, axis=1)
            ious = []
            for style in styles:
                a, b = [tile(p / (style + ".png"))[..., 3] >= 0.5 for p in (rest, trial)]
                ious.append(float((a & b).sum() / (a | b).sum()))
            rows.append((error[12:14].mean(), error[14:16].mean(), np.mean(ious)))
    return {
        k: dict(zip(("ankle_px", "toe_px", "pair_iou"), np.mean(v, axis=0).tolist()))
        for k, v in changes.items()
    }


def evaluate(root, reviews):
    stamp = sha256()
    frozen = []
    for b, v, _, dest, _, styles in inputs(root, root):
        data = dict(np.load(root / f"results-{b}-{v}.npz"))
        for key in sorted(data):
            stamp.update(data[key].tobytes())
        frozen.append((b, v, dest, styles, data))
    name = root.name
    print("Frozen", name, stamp.hexdigest(), flush=True)
    keys = ("turn", "beam", "retry")
    reviews[name] = review_leg_shading.clips(
        [
            (
                f"{b}/{v}",
                dest,
                {k: data[k] for k in keys},
                {style: {k: data[k + style] for k in keys} for style in styles},
            )
            for b, v, dest, styles, data in frozen
        ],
        points=keys,
        labels=keys,
    )
    heights = read(root / "heights.json") if name not in TEST else None
    soles = {}
    rows = []
    for b, v, dest, styles, data in frozen:
        for i, d in enumerate(dest):
            step = d.parent.name
            z = heights[b][step] if heights else read(d / "sole.json")["height"]
            soles[b + "/" + step] = z
            truth = rig(read(d / "joints.json"), 96)
            labels = {}
            for s in styles:
                with Image.open(d / (s + ".png")) as im:
                    a = np.asarray(im.convert("RGBA"))
                labels[s] = np.where(a[..., 3] < 128, 0, np.where(a[..., 0] > a[..., 2], 1, 2))
            scores = {}
            for k in METHODS:
                p = data[k][i]
                err = np.linalg.norm((p - truth)[10:16], axis=1)
                foot = float(err[2:].mean())
                flipped = np.linalg.norm(p[12:16] - truth[[13, 12, 15, 14]], axis=1).mean()
                sides = err[2:].reshape(2, 2).mean(0)
                scores[k] = dict(
                    knee=float(err[:2].mean()),
                    ankle=float(err[2:4].mean()),
                    toe=float(err[4:].mean()),
                    right_ankle=float(err[3]),
                    right_toe=float(err[5]),
                    foot=foot,
                    unordered=float(min(foot, flipped)),
                    lower=float(sides[np.argmin(z)]),
                    higher=float(sides[1 - np.argmin(z)]),
                    layers=[side_scores(data[k + s][i], labels[s]) for s in styles],
                )
            rows.append(
                dict(
                    case=f"{name}/{b}/{v}/{step}",
                    lowest_cm=min(z) * 100,
                    clip=f"{name}/{b}/{v}",
                    styles=styles,
                    scores=scores,
                )
            )
    if name in REPLAY:
        previous = read(REPORTS / "leg-shading.json")["studies"][name]["scores"]["occlusion"]
        base = summary(rows)["scores"]["turn"]
        for metric in ("foot", "pair_iou", "side_iou"):
            np.testing.assert_allclose(base[metric], previous[metric], atol=1e-10, rtol=0)
    return rows, stamp.hexdigest(), list(soles.values())


def stats(rows):
    out = summary(rows)
    clips = sorted({r["clip"] for r in rows})
    for key, score in out["scores"].items():
        for metric in ("ankle", "toe", "unordered", "lower", "higher"):
            score[metric] = float(np.mean([r["scores"][key][metric] for r in rows]))
        deltas = np.array(
            [
                [
                    np.mean([layer[m] for layer in row["scores"][key]["layers"]])
                    - np.mean([layer[m] for layer in row["scores"]["turn"]["layers"]])
                    for m in ("pair_iou", "iou")
                ]
                for row in rows
            ]
        )
        means = np.stack([deltas[[r["clip"] == clip for r in rows]].mean(0) for clip in clips])
        score.update(
            pair_wins=int((means[:, 0] > 0).sum()),
            side_wins=int((means[:, 1] > 0).sum()),
            worst_side_change=float(deltas[:, 1].min()),
            worst_side_case=rows[deltas[:, 1].argmin()]["case"],
        )
    return dict(clips=len(clips), **out)


def floor(heights):
    z = np.array(heights)
    y = z.min(1)
    return dict(
        body_poses=len(y),
        min_cm=float(y.min() * 100),
        max_cm=float(y.max() * 100),
        outside_one_cm=int((abs(y) > 0.01).sum()),
        both_over_two_cm=int((y > 0.02).sum()),
        gap_over_two_cm=int((np.ptp(z, axis=1) > 0.02).sum()),
    )


def report(results, probe):
    studies = {
        k: dict(**stats(rows), sha256=stamp, floor=floor(z)) for k, (rows, stamp, z) in results.items()
    }
    for key, names in [("replay", REPLAY), ("test", TEST)]:
        rows = [r for n in names for r in results[n][0]]
        studies[key] = dict(**stats(rows), floor=floor([z for n in names for z in results[n][2]]))
    studies["airborne"] = stats([r for r in results[CONFIRM][0] if r["lowest_cm"] > 2])
    example = next(r for r in results["glare"][0] if r["case"] == "glare/jumper/left-39/step-01")
    return dict(
        studies=studies,
        probe=probe,
        example=example,
        post_hoc_on_replay_and_test=["retry", "linked"],
        diagnostics=[
            r
            for k in ("push", "shadow")
            for r in results[k][0]
            if r["case"] in ("push/stroller/left-12/push-08", "shadow/traveler/right-77/arc-00")
        ],
    )


if __name__ == "__main__":
    reviews = {}
    results = {}
    for name in (*REPLAY, *TEST, CONFIRM, "curl"):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / name
            root.mkdir()
            render(root, Path(f"configs/blender-turn-{name}.json"))
            if name == "curl":
                probe = curl_probe(root)
                continue
            if name not in TEST:
                sole_check(root)
            build_body(root)
            with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
                list(pool.map(fit, [(root, *job) for job in inputs(root, root)]))
            results[name] = evaluate(root, reviews)
    review_leg_shading.write(reviews, refinement=True)
    (REPORTS / "foot-refinement.json").write_text(json.dumps(report(results, probe), indent=2) + "\n")
