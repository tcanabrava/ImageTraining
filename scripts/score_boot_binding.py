"""What does knowing the ankle binding buy with shape, poses and cameras held fixed?"""

from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

import boot_solids
import boot_visibility
from garment_skeleton import rig
from foot_refinement import masks as leg_masks
from leg_shading import visible_side
from loft_boots import CONFIRM, DESIGNS, FLEX
from project_boot_turn import build_body
from review_leg_shading import spans
from score_boot_oracle import REPORTS, byte, freeze, jobs, run
from score_boot_shape import setup
from score_garment_skeleton import read
from score_moving_legs import render

MOTIONS = ("bank", "planted", "hop")
STYLES = (*DESIGNS, CONFIRM)
MODES = ("rigid", *FLEX)
METHODS = (*MODES, "base", "shell", "selected")
METRICS = ("pair", "ankle", "side", "missed", "extra")


def shared(job):
    """Supply the same four references even if Blender produces subpixel differences."""
    return (*job[:-1], ["boots-" + s for s in STYLES])


def predict(job):
    job = shared(job)
    freeze(job)
    project(job)


def project(job):
    root, body, view = job[:3]
    frozen, arts, rest, path, paint, _ = setup(job)
    poses = [boot_solids.bodies(l, a, d) for l, d, a, _ in path]
    output = {"points": frozen["guarded"]}
    for style, art in arts.items():
        alpha = art[..., 3]
        base = frozen["base_" + style]
        fit = boot_solids.coverage(rest, path, alpha, paint, controls=True)
        masks = {"rigid": fit["solid"], "shell": fit["shell"], "selected": fit["selected"]}
        for mode, width in FLEX.items():
            masks[mode] = np.stack(
                [boot_solids.cover(rest, pose, fit["params"], paint, flex_width=width) for pose in poses]
            )
        predictions = {k: byte(0.5 * (base / 255.0 + mask)) for k, mask in masks.items()}
        predictions["base"] = base
        output[style] = np.stack([predictions[m] for m in METHODS], axis=1)
        output[style + "_solid"] = fit["decision"]["chosen"] == "solid"
    np.savez(root / f"binding-{body}-{view}.npz", **output)


def targets(folder, style):
    frames = []
    for mode in MODES:
        suffix = "" if mode == "rigid" else "-" + mode
        with Image.open(folder / (style + suffix + ".png")) as im:
            frames.append(np.asarray(im.convert("RGBA")))
    return np.stack(frames)


def ankle_region(points):
    y, x = np.mgrid[:96, :96] + 0.5
    return np.logical_or.reduce([(x - u) ** 2 + (y - v) ** 2 <= 25 for u, v in points[12:14]])


def extend_pitch(legs, delta, angles, target):
    """Try another 5 to 25 degrees only when a foot reaches the refinement limit."""
    if not (abs(angles[:, 2]) == 25).any():
        return angles
    options, silhouettes = [], []
    for leg, start in zip(legs, angles, strict=True):
        pitch = start[2]
        a = np.tile(start, (6 if abs(pitch) == 25 else 1, 1))
        a[:, 2] += np.sign(pitch) * 5 * np.arange(len(a))
        options.append(a)
        silhouettes.append(leg_masks(leg, delta, a, 0, 3))
    joint = np.maximum(silhouettes[0][:, None], silhouettes[1][None])
    loss = np.square(joint - target).sum((2, 3))
    i, j = np.unravel_index(loss.argmin(), loss.shape)
    return np.stack((options[0][i], options[1][j]))


def pitch_control(job):
    """Intervene only in rigid coverage. Keep the 60/40 transfer frozen."""
    root, _, _, _, dest, targets, _ = job
    frozen, arts, rest, path, paint, _ = setup(job)
    extended = np.stack([extend_pitch(l, d, a, y) for (l, d, a, _), y in zip(path, targets, strict=True)])
    poses = read(root / "poses.json")["poses"]
    known = frozen["angles"].copy()
    known[:, :, 2] = [poses[folder.parent.name][7:9] for folder in dest]
    original = frozen["angles"]
    error = np.abs(np.stack((original, extended))[:, :, :, 2] - known[:, :, 2])
    result = {}
    params = {s: boot_solids.fit(rest, art[..., 3], paint)[0] for s, art in arts.items()}
    for key, angles in (("extended", extended), ("known", known)):
        bodies = [boot_solids.bodies(l, a, d) for (l, d, _, _), a in zip(path, angles, strict=True)]
        for s, p in params.items():
            mask = np.stack([boot_solids.cover(rest, b, p, paint) for b in bodies])
            result[key, s] = byte(0.5 * (frozen["base_" + s] / 255.0 + mask)) >= 128
    return result, error, int((original[:, :, 2] != extended[:, :, 2]).sum())


def scores(actual, labels, region):
    """All rendered bindings crossed with all predictors for one frame."""
    t = actual[:, None]
    p = labels[None]
    union = (t > 0) | (p > 0)
    shared = (t > 0) & (p > 0)
    count = lambda a: a.sum(axis=(-2, -1))
    u, i = count(union), count(shared)
    wrong = count(shared & (t != p))
    return np.stack(
        [
            i / u,
            count(shared & region) / np.maximum(1, count(union & region)),
            (i - wrong) / (u + wrong),
            count((t > 0) & (p == 0)),
            count((p > 0) & (t == 0)),
        ],
        axis=-1,
    )


def evaluate(job):
    root, body, view, refs, dest, _, styles = shared(job)
    data = dict(np.load(root / f"binding-{body}-{view}.npz"))
    pitch, error, changed = pitch_control(shared(job))
    series = []
    for style in styles:
        neutral = targets(refs[0], style)[..., 3]
        delta = np.abs(neutral.astype(int) - neutral[0])
        rows, review, changes, disagreement, stable = [], [], [], [], []
        pitch_scores = []
        for i, folder in enumerate(dest):
            # All target equipment and joint reads are confined to scoring.
            rgba = targets(folder, style)
            truth = np.where(rgba[..., 3] < 128, 0, np.where(rgba[..., 0] > rgba[..., 2], 1, 2))
            region = ankle_region(rig(read(folder / "joints.json"), 96))
            labels = np.stack([visible_side(a, data["points"][i]) for a in data[style][i]])
            rows.append(scores(truth, labels, region))
            changes.append(scores(truth, truth, region))
            fixed = labels[METHODS.index("rigid")] > 0
            candidates = np.stack([fixed, pitch["extended", style][i], pitch["known", style][i]])
            pitch_scores.append(scores(truth, candidates, region)[..., 0])
            stable.append(
                [int(((truth > 0).all(0) & ~fixed).sum()), int(((truth == 0).all(0) & fixed).sum())]
            )
            masks = labels[: len(MODES)] > 0
            disagreement.append(int((masks.any(0) != masks.all(0)).sum()))
            review.append(
                dict(
                    frame=folder.parent.name,
                    truth=[spans(t) for t in truth],
                    fit=[spans(m) for m in labels[: len(MODES)]],
                    pitch=[spans(m) for m in candidates[1:]],
                )
            )
        series.append(
            dict(
                case=f"{root.name}/{body}/{view}/{style}",
                scores=np.stack(rows),
                changes=np.stack(changes),
                stable=np.array(stable),
                pitch_scores=np.stack(pitch_scores),
                pitch_error=error,
                pitch_changed=changed,
                solid=bool(data[style + "_solid"]),
                neutral_max=int(delta.max()),
                neutral_pixels=int(((neutral >= 128) != (neutral[0] >= 128)).sum()),
                disagreement=disagreement,
                review=review,
            )
        )
    return series


def details(values):
    return dict(zip(METRICS, values.reshape(-1, len(METRICS)).mean(0).tolist(), strict=True))


def comparison(delta):
    return dict(
        mean=float(delta.mean()),
        better=int((delta > 0).sum()),
        worse=int((delta < 0).sum()),
        tied=int((delta == 0).sum()),
        worst=float(delta.min()),
        best=float(delta.max()),
    )


def extra_frame(pair, disagreement):
    """Choose one reference without target data, then exclude it from every score."""
    index = int(np.argmax(disagreement))
    choices = pair[index].argmax(axis=-1)
    held = np.delete(pair, index, axis=0).mean(0)
    return np.column_stack(
        (
            held[:, 0],
            held[:, MODES.index("broad")],
            np.diag(held),
            held[np.arange(len(MODES)), choices],
            held.max(axis=1),
        )
    )


def summarize(series, full=False):
    # [case, frame, true binding, fitted model, metric]
    table = np.stack([s["scores"] for s in series])
    exact = np.stack([s["changes"] for s in series])
    n = len(MODES)
    idx = np.arange(n)
    bound = table[:, :, idx, idx]
    baseline = table[:, :, :, METHODS.index("rigid")]
    errors = exact[:, :, :, 0, 3:].sum(-1)
    pair = table[:, :, :, :n, 0]
    clips = pair.mean(1)
    mean = clips.mean(0)
    # Across three indistinguishable neutral bindings, compare the best common
    # choice per design/view/clip to the best choice separately for each binding.
    common = clips.mean(1).max(1)
    separate = clips.max(2).mean(1)
    held = np.concatenate([extra_frame(p, s["disagreement"]) for p, s in zip(pair, series, strict=True)])
    result = dict(
        references=len(series),
        layers=int(np.prod(table.shape[:3])),
        solid_choices=sum(s["solid"] for s in series),
        max_neutral_alpha_difference=max(s["neutral_max"] for s in series),
        neutral_binary_differences=sum(s["neutral_pixels"] for s in series),
        pair_by_binding={
            m: dict(zip(METHODS, row.tolist(), strict=True))
            for m, row in zip(MODES, table[..., 0].mean((0, 1)), strict=True)
        },
        selected=details(table[:, :, :, METHODS.index("selected")]),
        rigid=details(baseline),
        invariant_missed_extra=np.stack([s["stable"] for s in series]).mean((0, 1)).tolist(),
        broad=details(table[:, :, :, MODES.index("broad")]),
        matched=details(bound),
        matched_change=comparison(bound[..., 0] - baseline[..., 0]),
        matched_on_flexible=comparison(bound[:, :, 1:, 0] - pair[:, :, 1:, 0]),
        rigid_target_iou=exact[:, :, :, 0, 0].mean((0, 1)).tolist(),
        changed_pixels=errors.mean((0, 1)).tolist(),
        best_fixed=float(mean.mean(0).max()),
        best_fixed_per_binding=float(mean.max(1).mean()),
        best_common_per_clip=float(common.mean()),
        best_separate_per_clip=float(separate.mean()),
        extra_frame=dict(
            zip(
                ("rigid", "broad", "matched", "calibrated", "best_per_clip"),
                held.mean(0).tolist(),
                strict=True,
            )
        ),
    )
    views = {s["case"].rsplit("/", 1)[0]: s for s in series}
    pitch = np.stack([s["pitch_scores"] for s in series])
    np.testing.assert_array_equal(pitch[..., 0], baseline[..., 0])
    result["pitch_control"] = dict(
        changed_feet=sum(s["pitch_changed"] for s in views.values()),
        degrees=np.stack([s["pitch_error"] for s in views.values()]).mean((0, 2, 3)).tolist(),
        pair=pitch.mean((0, 1, 2)).tolist(),
        change=comparison(pitch[..., 1] - pitch[..., 0]),
    )
    if full:
        result["methods"] = {m: details(table[:, :, :, j]) for j, m in enumerate(METHODS)}
        result["by_binding"] = {}
        for i, m in enumerate(MODES):
            diff = bound[:, :, i, 0] - baseline[:, :, i, 0]
            a, b = np.unravel_index(errors[:, :, i].argmax(), diff.shape)
            result["by_binding"][m] = dict(
                matched=details(bound[:, :, i]),
                rigid=details(baseline[:, :, i]),
                change=comparison(diff),
                clip_change=comparison(diff.mean(1)),
                exact_cross_iou=exact[:, :, i, :, 0].mean((0, 1)).tolist(),
                changed_layers=int((errors[:, :, i] > 0).sum()),
                most_changed=dict(
                    case=series[a]["case"], frame=series[a]["review"][b]["frame"], pixels=int(errors[a, b, i])
                ),
            )
    return result


def report(series):
    old = read(REPORTS / "boot-shape.json")
    digest = sha256()
    for s in series:
        digest.update(s["case"].encode())
        digest.update(json.dumps(s["review"], sort_keys=True).encode())
    sweep = [s for s in series if s["case"].startswith("ankle/")]
    series = [s for s in series if not s["case"].startswith("ankle/")]
    results = dict(
        modes=MODES, sha256=digest.hexdigest(), total=summarize(series, True), motions={}, designs={}
    )
    for name in MOTIONS:
        cases = [s for s in series if s["case"].startswith(name + "/")]
        results["motions"][name] = summarize(cases)
        # Reproduce all 600 layers used for the previous shape claim.
        original = [s for s in cases if s["case"].endswith("-armor") == (name == "hop")]
        for m in ("base", "selected"):
            previous = old[name]["new"]["scores"][m]
            now = details(np.stack([s["scores"][:, 0, METHODS.index(m)] for s in original]))
            np.testing.assert_allclose(
                [now[k] for k in ("pair", "side")],
                [previous[k] for k in ("pair", "side")],
                rtol=0,
                atol=1e-10,
            )
    for design in STYLES:
        results["designs"][design] = summarize([s for s in series if s["case"].endswith("-" + design)])
    stress = summarize(sweep, True)
    for key, frames in [("zero", [0, 6]), ("peak", [3, 9])]:
        exact = np.stack([s["changes"][frames] for s in sweep])
        table = np.stack([s["scores"][frames] for s in sweep])
        stress[key] = dict(
            changed_pixels=exact[:, :, :, 0, 3:].sum(-1).mean((0, 1)).tolist(),
            pair_by_binding=table[:, :, :, : len(MODES), 0].mean((0, 1)).tolist(),
        )
    results["ankle_sweep"] = stress
    return results


def write(series):
    results = report(series)
    (REPORTS / "boot-binding.json").write_text(json.dumps(results, indent=2) + "\n")
    output = Path("runs/boot-binding/review.html")
    output.parent.mkdir(exist_ok=True, parents=True)
    records = [dict(case=s["case"], frames=s["review"]) for s in series]
    page = Path("scripts/boot_binding.html").read_text()
    output.write_text(
        page.replace("PAYLOAD", json.dumps(records, separators=(",", ":")).replace("<", "\\u003c"))
    )
    print(output)


if __name__ == "__main__":
    series = []
    for name in (*MOTIONS, "ankle"):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / name
            root.mkdir()
            render(root, Path(f"configs/blender-turn-{name}.json"), lofts=STYLES, bindings=MODES)
            build_body(root)
            boot_visibility.build(root)
            run(root, predict)
            for job in jobs(root):
                series.extend(evaluate(job))
    write(series)
