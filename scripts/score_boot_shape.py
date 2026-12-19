"""Test one-view boot geometry on paired MakeClothes and independently shaped footwear."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

import boot_shape
import boot_solids
import boot_visibility
from leg_shading import visible_side
from loft_boots import CONFIRM, DESIGNS
from review_leg_shading import spans
from score_boot_oracle import REPORTS, byte, frames, freeze, jobs, reference, run
from score_garment_skeleton import read
from score_leg_identity import side_scores
from score_moving_legs import render
from project_boot_clip import tile
from project_boot_turn import build_body
from turn_pose import oriented_legs, rotations

REPLAY = ("bank", "planted")
METHODS = ("base", "depth", "center", "flex", "solid", "selected")


def motion(name):
    return "bank" if name == "offset" else name


def setup(job):
    root, body, view, refs, _, _, styles = job
    frozen = dict(np.load(root / f"frozen-{body}-{view}.npz"))
    template, draw, q, arts = reference(root, refs[0], styles)
    rest = oriented_legs(template, draw, q, rotations(template, q, [0])[0])
    path = frames(template, draw, q, frozen["yaw"], frozen["angles"], frozen["delta"])
    paint = boot_visibility.painter(root / "depth.so")
    return frozen, arts, rest, path, paint, (template, draw, q)


def predict(job):
    root, body, view = job[:3]
    frozen, arts, rest, path, paint, _ = setup(job)
    out = {"points": frozen["guarded"]}
    for s, art in arts.items():
        base = frozen["base_" + s]
        out["base_" + s] = base
        fits = boot_shape.fit(rest, art[..., 3], paint)
        for k, (meshes, error, p) in fits.items():
            cover = boot_shape.project(path, meshes, paint)
            out[k + "_" + s] = byte(0.5 * (cover + base / 255.0))
            out[k + "_fit_" + s] = [error, *p]
    np.savez(root / f"shape-{body}-{view}.npz", **out)
    print("Predicted", root.name, body, view, flush=True)


def evaluate(job):
    root, body, view, refs, dest, _, styles = job
    data = dict(np.load(root / f"shape-{body}-{view}.npz"))
    choice = dict(np.load(root / f"choice-{body}-{view}.npz"))
    for s in styles:
        np.testing.assert_array_equal(data["depth_" + s], choice["depth_" + s])
    data.update(choice)
    stamp = sha256()
    for key in sorted(data):
        stamp.update(data[key].tobytes())
    rows, items = [], []
    for i, d in enumerate(dest):
        for style in styles:
            with Image.open(d / (style + ".png")) as im:
                image = np.asarray(im.convert("RGBA"))
            actual = np.where(image[..., 3] < 128, 0, np.where(image[..., 0] > image[..., 2], 1, 2))
            case = f"{root.name}/{body}/{view}/{d.parent.name}/{style}"
            shell, solid = data["losses_" + style]
            record = dict(case=case, target=spans(actual), choice="solid" if solid < shell else "shell")
            scores = {}
            for key in METHODS:
                a = data[key + "_" + style][i]
                mask = visible_side(a, data["points"][i])
                metrics = side_scores(mask, actual)
                scores[key] = dict(
                    pair=metrics["pair_iou"],
                    side=metrics["iou"],
                    missed=int(((actual > 0) & (mask == 0)).sum()),
                    extra=int(((actual == 0) & (mask > 0)).sum()),
                )
                if key in ("depth", "center", "flex"):
                    fit = data[key + "_fit_" + style]
                    scores[key].update(loss=float(fit[0]), centered=bool(fit[3] == 0))
                if key == "selected":
                    scores[key]["used_solid"] = bool(solid < shell)
                if key in ("base", "depth", "solid"):
                    record[key] = spans(mask)
            items.append(record)
            rows.append(
                dict(
                    case=case,
                    clip=f"{root.name}/{body}/{view}",
                    style=style,
                    independent=style in {"boots-" + s for s in (*DESIGNS, CONFIRM)},
                    scores=scores,
                )
            )
    return rows, items, stamp.hexdigest()


def summary(rows):
    result = {}
    clips = sorted({r["clip"] for r in rows})
    for key in METHODS:
        scores = [r["scores"][key] for r in rows]
        totals = {m: float(np.mean([s[m] for s in scores])) for m in scores[0]}
        gain = np.array([r["scores"][key]["pair"] - r["scores"]["depth"]["pair"] for r in rows])
        mean = np.array([gain[[r["clip"] == c for r in rows]].mean() for c in clips])
        totals.update(
            better=int((gain > 0).sum()),
            worse=int((gain < 0).sum()),
            clip_wins=int((mean > 0).sum()),
            clip_losses=int((mean < 0).sum()),
            worst=float(gain.min()),
            worst_case=rows[gain.argmin()]["case"],
        )
        vs_base = np.array([r["scores"][key]["pair"] - r["scores"]["base"]["pair"] for r in rows])
        totals.update(better_than_base=int((vs_base > 0).sum()), worse_than_base=int((vs_base < 0).sum()))
        result[key] = totals
    choices = {}
    for r in rows:
        choices.setdefault((r["clip"], r["style"]), []).append(r)
    counts = dict(wins=0, losses=0, ties=0)
    for group in choices.values():
        delta = sum(r["scores"]["solid"]["pair"] - r["scores"]["depth"]["pair"] for r in group)
        if not group[0]["scores"]["selected"]["used_solid"]:
            delta = -delta
        counts["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
    return dict(clips=len(clips), layers=len(rows), choices=counts, scores=result)


def collect(root):
    results = run(root, evaluate)
    rows = [r for group, _, _ in results for r in group]
    items = [r for _, group, _ in results for r in group]
    digest = sha256("".join(stamp for _, _, stamp in results).encode()).hexdigest()
    stats = summary([r for r in rows if not r["independent"]])
    previous = read(REPORTS / "boot-oracle.json")["studies"][motion(root.name)]
    for key, old in [("base", "base"), ("depth", "hybrid")]:
        np.testing.assert_allclose(
            [stats["scores"][key]["pair"], stats["scores"][key]["side"]],
            [previous["scores"][old]["iou"], previous["side_iou"][old]],
            atol=1e-10,
            rtol=0,
        )
    return rows, items, digest


def select(job):
    root, body, view = job[:3]
    frozen, arts, rest, path, paint, _ = setup(job)
    out = {}
    for s, art in arts.items():
        masks = boot_solids.coverage(rest, path, art[..., 3], paint, controls=True)
        for k, m in (("depth", "shell"), ("solid", "solid"), ("selected", "selected")):
            out[k + "_" + s] = byte(0.5 * (frozen["base_" + s] / 255.0 + masks[m]))
        out["losses_" + s] = masks["losses"]
    np.savez(root / f"choice-{body}-{view}.npz", **out)
    print("Selected", root.name, body, view, flush=True)


def pixel_art(art, size):
    """Quantize only the neutral alpha. Keep the same target and body observations."""
    factor = 96 // size
    reduced = art[..., 3].reshape(size, factor, size, factor).mean((1, 3)) >= 0.5
    mask = reduced.repeat(factor, 0).repeat(factor, 1)
    return np.repeat(mask[..., None], 4, axis=2).astype(float)


def stress(job):
    from score_boot_oracle import alpha, mix
    from project_moving_boots import layers
    from turn_boot import transfer_frames

    root, body, view = job[:3]
    frozen, arts, rest, path, paint, projection = setup(job)
    path = [(l, d, a, p) for (l, d, a, _), p in zip(path, frozen["points"], strict=True)]
    results = {}
    for size in (96, 48):
        binary = {s: pixel_art(art, size) for s, art in arts.items()}
        transfer = transfer_frames(*projection, path, binary)
        for s, art in binary.items():
            ref = str(size) + s
            base = mix(alpha(layers(art, projection[2], frozen["moving"])), alpha(transfer[s]["combined"]))
            masks = boot_solids.coverage(rest, path, art[..., 3], paint, controls=True)
            results["base" + ref] = base
            for key in ("shell", "solid", "selected"):
                results[key + ref] = byte(0.5 * (base / 255.0 + masks[key]))
            results["choice" + ref] = masks["decision"]["chosen"] == "solid"
    np.savez(root / f"binary-{body}-{view}.npz", **results)
    print("Quantized", root.name, body, view, flush=True)


def measure_binary(root):
    groups = {}
    for _, body, view, refs, dest, _, styles in jobs(root):
        data = dict(np.load(root / f"binary-{body}-{view}.npz"))
        clean = dict(np.load(root / f"choice-{body}-{view}.npz"))
        for style in styles:
            truth = np.stack([tile(d / (style + ".png"))[..., 3] for d in dest]) >= 0.5
            old = clean["losses_" + style]
            independent = style in {"boots-" + s for s in (*DESIGNS, CONFIRM)}
            for size in (96, 48):
                ref = str(size) + style
                row = dict(switched=int(data["choice" + ref] != (old[1] < old[0])))
                for key in ("base", "shell", "solid", "selected"):
                    mask = data[key + ref] >= 128
                    row[key] = float(np.mean((mask & truth).sum((1, 2)) / (mask | truth).sum((1, 2))))
                name = ("new" if independent else "original") + str(size)
                groups.setdefault(name, []).append(row)
    return groups


def stress_report(results):
    totals = {}
    for name in (*REPLAY, "hop"):
        for key, rows in results[name][3].items():
            totals.setdefault(key, []).extend(rows)
    return {
        key: dict(
            references=len(rows),
            switched=sum(r["switched"] for r in rows),
            **{m: float(np.mean([r[m] for r in rows])) for m in ("base", "shell", "solid", "selected")},
        )
        for key, rows in totals.items()
    }


def report(results):
    groups = {}
    for name, (rows, _, digest, _) in results.items():
        groups[name] = dict(
            sha256=digest,
            original=summary([r for r in rows if not r["independent"]]),
            new=summary([r for r in rows if r["independent"]]),
        )
    draws = [r for name in REPLAY for r in results[name][0] if r["independent"]]
    groups["designs"] = {
        s: summary([r for r in draws if r["style"] == s]) for s in sorted({r["style"] for r in draws})
    }
    groups["original"] = summary(
        [r for name in (*REPLAY, "hop") for r in results[name][0] if not r["independent"]]
    )
    groups["independent"] = summary(
        [r for name in (*REPLAY, "hop") for r in results[name][0] if r["independent"]]
    )
    groups["binary"] = stress_report(results)
    return groups


def write(results):
    (REPORTS / "boot-shape.json").write_text(json.dumps(report(results), indent=2) + "\n")
    output = Path("runs/boot-shape/review.html")
    output.parent.mkdir(exist_ok=True, parents=True)
    records = [item for _, review, _, _ in results.values() for item in review]
    page = Path("scripts/boot_shape.html").read_text()
    output.write_text(
        page.replace("PAYLOAD", json.dumps(records, separators=(",", ":")).replace("<", "\\u003c"))
    )
    print(output)


if __name__ == "__main__":
    results = {}
    for name in (*REPLAY, "hop", "offset"):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / name
            root.mkdir()
            source = motion(name)
            render(
                root,
                Path(f"configs/blender-turn-{source}.json"),
                lofts=(CONFIRM,) if name == "hop" else DESIGNS,
                outward=0.04 if name == "offset" else 0.0,
            )
            build_body(root)
            run(root, freeze)
            boot_visibility.build(root)
            run(root, predict)
            run(root, select)
            if name != "offset":
                run(root, stress)
            results[name] = (*collect(root), measure_binary(root) if name != "offset" else {})
    write(results)
