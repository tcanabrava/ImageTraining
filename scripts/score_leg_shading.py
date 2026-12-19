"""Evaluate leg shading and boot visibility, keeping the predicted alpha fixed."""

from hashlib import sha256
import os
import subprocess
from pathlib import Path
import json
import tempfile

import numpy as np
from PIL import Image

from garment_skeleton import rig
from leg_identity import link_legs, side_mask
from leg_shading import shaded_legs, visible_side
from project_boot_turn import build_body
import review_leg_shading
from score_boot_turn import inputs
from score_garment_skeleton import read
from score_leg_identity import cache, measure, side_scores, summary
from score_moving_legs import render

LIGHTS = {
    "Key": [[-3.4, 1.8, 1.5], 590, 2],
    "Fill": [[2.5, -1, 2.1], 90, 3],
    "Rim": [[-1.2, -2.5, 2], 110, 3],
}


def relight(root):
    """Render only the bare body under an opposing low key light."""
    dest = root / "relit"
    dest.mkdir()
    data = json.loads((root / "poses.json").read_text())
    data.update(lights=LIGHTS, styles={})
    (dest / "poses.json").write_text(json.dumps(data))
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
            dest,
        ],
        env=dict(
            os.environ, BLENDER_USER_RESOURCES=str(root / "profile"), ALSOFT_DRIVERS="null", TMPDIR=str(dest)
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode:
        raise RuntimeError(proc.stdout[-2000:])
    print("relit", root.name, flush=True)


REPLAYS = ("challenge", "crossing", "stride", "bias")
TEST = ("shadow", "glare")


def frames(dest):
    images = []
    for d in dest:
        with Image.open(d / "base.png") as im:
            images.append(np.asarray(im.convert("RGBA")))
    return np.stack(images)


def paths(points, tiles, relit):
    guarded = link_legs(points, guard_ends=True)[0]
    depth = link_legs(points, guard_ends=True, depth=True)[0]
    shaded, _, evidence = shaded_legs(points, tiles)
    alt, _, other = shaded_legs(points, relit)
    flat = tiles.copy()
    flat[..., :3] = 128
    control = shaded_legs(points, flat)[0]
    np.testing.assert_array_equal(control, guarded)
    models = dict(
        turn=points,
        guarded=guarded,
        height=depth,
        shade=shaded,
        relit=alt,
        occlusion=guarded,
        both=shaded,
        relit_both=alt,
    )
    for k in ("open", "all"):
        models[k] = link_legs(points, guard_ends=True, reverse=evidence["slope"] > 0.15 and evidence[k] < -5)[
            0
        ]
    return models, dict(original=evidence, relit=other)


def freeze(root):
    stamp = sha256()
    frozen = []
    stress = []
    diagnostics = {}
    for b, v, _, dest, _, styles in inputs(root, root):
        name = b + "/" + v
        tiles = frames(dest)
        alt = frames([root / "relit" / d.relative_to(root) for d in dest])
        # Only the illumination varies. Use identical input geometry, masks and alpha.
        alt[..., 3] = tiles[..., 3]
        with np.load(root / f"{b}_{v}.npz") as f:
            p = f["turn"]
            models, info = paths(p, tiles, alt)
            diagnostics[name] = info
            reverse = p.copy()
            reverse[:, 10:16] = p[:, [11, 10, 13, 12, 15, 14]]
            flipped, _ = paths(reverse, tiles, alt)
            for group in (models, flipped):
                for points in group.values():
                    stamp.update(points.tobytes())
            masks = {}
            for s in styles:
                alpha = f[s]
                masks[s] = {}
                for k, points in models.items():
                    label = visible_side if k in ("both", "occlusion", "relit_both") else side_mask
                    mask = np.stack([label(a, q) for a, q in zip(alpha, points, strict=True)])
                    stamp.update(mask.tobytes())
                    masks[s][k] = mask
        frozen.append((name, dest, models, masks))
        stress.append((name, dest, flipped, {}))
    print("Frozen", root.name, stamp.hexdigest(), flush=True)
    return frozen, stress, diagnostics, stamp.hexdigest()


def stats(rows):
    # All comparisons below use the existing automatic (guarded) fit.
    result = summary(rows)
    for k, s in result["scores"].items():
        pairs = [(r["scores"][k], r["scores"]["guarded"]) for r in rows]
        d = np.array([a["foot"] - b["foot"] for a, b in pairs])
        s.update(better=int((d < 0).sum()), worse=int((d > 0).sum()))
        if result["layers"]:
            gains = np.array(
                [x["iou"] - y["iou"] for a, b in pairs for x, y in zip(a["layers"], b["layers"], strict=True)]
            )
            s.update(
                better_layers=int((gains > 0).sum()),
                worse_layers=int((gains < 0).sum()),
                worst_loss=float(gains.min()),
            )
            if s["pair_iou"] != result["scores"]["guarded"]["pair_iou"]:
                raise ValueError("Pair mask changed")
    return result


def inspect_loss(frozen, rows):
    """Post-hoc sensitivity to the ankle and toe positions on the largest side IoU loss."""
    row, index = min(
        ((r, i) for r in rows for i in range(len(r["scores"]["both"]["layers"]))),
        key=lambda ri: ri[0]["scores"]["both"]["layers"][ri[1]]["iou"]
        - ri[0]["scores"]["guarded"]["layers"][ri[1]]["iou"],
    )
    _, dest, models, masks = next(data for data in frozen if data[0] == row["clip"])
    frame = next(i for i, d in enumerate(dest) if d.parent.name == row["case"].split("/")[-1])
    style = list(masks)[index]
    with Image.open(dest[frame] / (style + ".png")) as im:
        image = np.asarray(im.convert("RGBA"))
    target = np.where(image[..., 3] < 128, 0, np.where(image[..., 0] > image[..., 2], 1, 2))
    truth = rig(read(dest[frame] / "joints.json"), 96)
    alpha = (masks[style]["both"][frame] > 0).astype(np.uint8) * 255
    predicted = models["both"][frame]
    result = dict(
        case=row["case"] + "/" + style,
        foot_errors=np.linalg.norm((predicted - truth)[12:16], axis=1).tolist(),
    )
    for name, ids in (
        ("predicted", []),
        ("left_toe", [14]),
        ("right_toe", [15]),
        ("left_foot", [12, 14]),
        ("right_foot", [13, 15]),
    ):
        p = predicted.copy()
        p[ids] = truth[ids]
        result[name] = side_scores(visible_side(alpha, p), target)
    return result


def evaluate(root, name, reviews=None):
    frozen, stress, evidence, stamp = freeze(root)
    rows = measure(frozen, name)
    reversed_rows = [r for r in measure(stress, name) if not r["anchor"]]
    result = stats(rows)
    result["loss_diagnostic"] = inspect_loss(frozen, rows)
    if name in REPLAYS:
        previous = read(Path("docs/benchmarks/leg-identity.json"))["studies"][name]["scores"]
        for k, old in [("guarded", "guarded"), ("height", "depth"), ("assisted", "assisted")]:
            for metric in ("foot", "knee", "side_iou", "pair_iou"):
                if not np.isclose(result["scores"][k][metric], previous[old][metric], atol=1e-10, rtol=0):
                    raise ValueError(f"{name} {k} {metric} baseline changed")
    clips = {}
    for clip in evidence:
        part = stats([r for r in rows if r["clip"] == clip])
        clips[clip] = dict(
            evidence=evidence[clip],
            foot={k: s["foot"] for k, s in part["scores"].items()},
            side_iou={k: s["side_iou"] for k, s in part["scores"].items()},
        )
    if reviews is not None:
        reviews[name] = review_leg_shading.clips(frozen)
    return rows, reversed_rows, dict(**result, clips=clips, reversed=stats(reversed_rows), predictions=stamp)


def report(studies):
    files = [Path(f"configs/blender-turn-{n}.json") for n in studies]
    files.extend(
        Path("scripts") / s
        for s in (
            "score_leg_shading.py",
            "leg_shading.py",
            "leg_identity.py",
            "score_leg_identity.py",
            "render_moving_legs.py",
            "render_mpfb_clothes_expanded.py",
            "render_mpfb_clothes.py",
            "leg_track.py",
            "moving_legs.py",
            "turn_pose.py",
            "turn_boot.py",
            "score_boot_turn.py",
            "score_moving_legs.py",
            "project_boot_clip.py",
            "project_boot_turn.py",
            "project_moving_boots.py",
            "garment_skeleton.py",
            "boot_overlap.py",
            "leg_raster.cpp",
            "export_leg_template.py",
            "export_turn_body.py",
        )
    )
    results = dict(
        studies={n: group[2] for n, group in studies.items()},
        hashes={str(p): sha256(p.read_bytes()).hexdigest() for p in files},
    )
    for key, names in (("development", REPLAYS), ("test", TEST)):
        rows = [r for n in names for r in studies[n][0]]
        results[key] = stats(rows)
        results[key + "_excluding_anchor"] = stats([r for r in rows if not r["anchor"]])
        results[key + "_reversed"] = stats([r for n in names for r in studies[n][1]])
    Path("docs/benchmarks/leg-shading.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    studies = {}
    reviews = {}
    for name in REPLAYS + TEST:
        with tempfile.TemporaryDirectory(dir="/tmp") as work:
            root = Path(work) / name
            render(root, Path(f"configs/blender-turn-{name}.json"))
            build_body(root)
            cache(root, True)
            relight(root)
            studies[name] = evaluate(root, name, reviews)
    report(studies)
    review_leg_shading.write(reviews)
