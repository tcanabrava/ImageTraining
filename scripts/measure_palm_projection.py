"""Choose the local refinement and projection rule on development. Score new frames once frozen."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_dense_palm import paired, trained
from measure_joint_grip import errors, pose
from measure_palm_anatomy import digest, fresh, summary
from measure_wrist import angle_error, twist_samples
from palm_projection import CONFIG, OUTPUT
from palm_sampling import extract
from refine_palm import load_local, projected_guide, projection, refine, two_mark_pose, two_mark_source
import train_dense_palm as dense
import train_joint_grip as joint
import train_palm_loss as loss

SPATIAL = "spatial_expanded"
MODES = ("screen", "base", "large")
OFFSETS = (-0.16, 0.0, 0.16)


def coordinates(initial, grip, unit, axes, source, scale):
    length, shear, width = projection(axes, source, scale)
    original = np.linalg.norm(initial[2:])
    axis = (unit * original).tolist()
    point = grip.tolist()
    joint_pose = point + axis
    return dict(
        angle=initial[:2] + axis,
        grip=point + initial[2:],
        joint=joint_pose,
        cross=joint_pose + [shear, width],
        full=point + (unit * length).tolist() + [shear, width],
    )


@torch.no_grad()
def proposals(dataset, seed, modes, hashes):
    root, size, scale, pairs = dataset
    # Never pass target rig metadata or labels to the predictor.
    clean = [(dict(folder=r["folder"]), ref) for r, ref in pairs]
    pack = extract((root, size, scale, clean), seed)
    hashes[str(joint.PARENT / f"seed-{seed}" / "attachment.pt")] = pack["parent_sha256"]
    model = trained(SPATIAL, pack, seed, hashes)
    initial = [pose(p) for p in (model(pack, slice(None)) * size).numpy()]
    records = {r["folder"]: dict(baseline=p) for (r, _), p in zip(clean, initial, strict=True)}
    models = {mode: load_local(mode, seed, hashes) for mode in modes}
    if "large" in models:
        refs = {ref["folder"]: ref["parts"][0] for _, ref in clean}
        images = [joint.image(joint.base_path(root, dict(folder=key))) for key in refs]
        markers = [[*src["origin"][:2], *src["axes"][0][:2]] for src in refs.values()]
        _, _, neutral = refine(models["large"], images, markers)
        orientations = dict(zip(refs, neutral, strict=True))
    for start in range(0, len(clean), 48):
        batch = clean[start : start + 48]
        images = [joint.image(joint.base_path(root, r)) for r, _ in batch]
        poses = initial[start : start + 48]
        for mode, local in models.items():
            for offsets in ([(0.0,), OFFSETS] if mode == "large" else [(0.0,)]):
                name = "views" if len(offsets) > 1 else mode
                predictions = refine(local, images, poses, mode != "screen", offsets)
                for (r, ref), p, (g, u, a) in zip(batch, poses, zip(*predictions, strict=True), strict=True):
                    variants = coordinates(p, g, u, a, ref["parts"][0], size / scale)
                    if name == "large":
                        for method, use_length in (("marks", False), ("relative", True)):
                            records[r["folder"]][method] = two_mark_pose(
                                p,
                                g,
                                u,
                                a,
                                orientations[ref["folder"]],
                                ref["parts"][0]["axes"][0][:2],
                                use_length,
                            )
                    for key, values in variants.items():
                        if name == "large" or key in ("joint", "full"):
                            records[r["folder"]][name + "_" + key] = values
    return records


def ensemble(predictions):
    # Average the predicted transforms in the local frame. Opposite width signs can
    # cancel in silhouette space. Keep the sign of the wider projection.
    p = np.asarray(predictions)
    point = p[:, :4].mean(0).tolist()
    if p.shape[1] == 6:
        width = p[:, 5]
        signed = np.copysign(np.abs(width).mean(), width[np.argmax(abs(width))])
        point.extend([float(p[:, 4].mean()), float(signed)])
    return point


def freeze(dataset, dest, modes, policy=None):
    cfg = joint.read(CONFIG)
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    records = {seed: proposals(dataset, seed, modes, hashes) for seed in cfg["seeds"]}
    if policy:
        if cfg != policy["config"] or hashes != policy["hashes"]:
            raise ValueError("Selected weights or configuration changed")
        methods = list(
            dict.fromkeys(
                [
                    "baseline",
                    "screen_joint",
                    "base_joint",
                    "large_angle",
                    "large_joint",
                    "large_cross",
                    "large_full",
                    "marks",
                    "relative",
                    policy["selected"],
                    policy["coordinates"],
                ]
            )
        )
        records = {
            s: {key: {m: v[m] for m in methods} for key, v in frames.items()} for s, frames in records.items()
        }
        combined = {
            key: {
                m: ensemble([r[key][m] for r in records.values()]) for m in ("baseline", policy["selected"])
            }
            for key in next(iter(records.values()))
        }
    else:
        combined = {}
    path = dest / "predictions.json"
    save_json(path, dict(records=records, ensemble=combined, hashes=hashes, config=cfg, policy=policy))
    return records, combined, digest(path)


def fitted(prior, p):
    if len(p) == 4:
        return banks.guide_for(prior, p)
    return projected_guide(p)


@torch.inference_mode()
def score(task):
    root, size, scale, row, ref, records, export = task
    key = row["folder"]
    cat = row["category"]
    body = banks.cached(joint.base_path(root, row))
    art = banks.cached(root / ref["folder"] / "unoccluded.png")
    full = banks.image(root / key / "unoccluded.png")
    target = banks.visible_target(full, banks.image(root / key / "matte.png"))
    (prior,) = banks.target_guides(banks.placement, root, row, ref, size, scale, banks.CPU)
    output = []
    for seed, poses in records.items():
        rec = dict(
            seed=seed,
            folder=key,
            motion=row["clip"],
            **{k: row[k] for k in ("body", "category", "view", "pose")},
        )
        for name, p in poses.items():
            source = ref["parts"][0]
            if name in ("marks", "relative"):
                source = two_mark_source(source)
            layer = banks.affine_fit(art, source, fitted(prior, p))
            visible = banks.apply_visibility(
                banks.visibility, body, layer, cat, banks.CPU, banks.thresholds[cat]["threshold"]
            )
            rec[name] = dict(
                visible=banks.silhouette_iou(visible, target),
                amodal=banks.silhouette_iou(layer, full),
                **errors(p[:4], row["parts"][0]),
            )
            if export and seed != "ensemble" and name in ("baseline", export[1]):
                path = export[0] / "review" / f"seed-{seed}" / key / f"{name}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                visible.save(path)
        output.append(rec)
    return output


def evaluate(stage, modes=MODES, policy=None):
    source = (CONFIG, OUTPUT) if policy else (loss.CONFIG, loss.OUTPUT)
    cfg = joint.read(source[0])
    dataset = fresh(cfg, source[1])
    root, size, scale, pairs = dataset
    dest = OUTPUT / stage
    records, combined, sha = freeze(dataset, dest, modes, policy)
    print("Frozen", stage, sha, flush=True)
    methods = list(next(iter(next(iter(records.values())).values())))
    inputs = {**records, **({"ensemble": combined} if combined else {})}
    tasks = [
        (
            root,
            size,
            scale,
            r,
            ref,
            {s: frames[r["folder"]] for s, frames in inputs.items()},
            (dest, policy["selected"]) if policy else None,
        )
        for r, ref in pairs
    ]
    with get_context("spawn").Pool(5, initializer=banks.initialize) as pool:
        results = [r for group in pool.imap(score, tasks, chunksize=3) for r in group]
    rows = [r for r in results if r["seed"] != "ensemble"]
    if not policy:
        baseline = {
            (r["folder"], r["seed"]): r[SPATIAL] for r in joint.read(dense.OUTPUT / "expanded/frames.json")
        }
        if any(r["baseline"] != baseline[r["folder"], r["seed"]] for r in rows):
            raise ValueError("Development control changed")
    save_json(dest / "frames.json", rows)
    poses = {
        s: {key: {m: p[:4] for m, p in row.items()} for key, row in frames.items()}
        for s, frames in records.items()
    }
    turns = twist_samples(dataset, poses, cfg["motions"])
    report = dict(
        prediction_sha256=sha,
        observations=len(rows),
        overall=summary(rows, methods),
        turn_mae={m: mean(angle_error(t["estimates"][m], t["truth"]) for t in turns) for m in methods},
    )
    for key in ("seed", "view", "motion", "category", "body"):
        report[key] = {
            str(v): summary([r for r in rows if r[key] == v], methods) for v in sorted({r[key] for r in rows})
        }
    if policy:
        averaged = [r for r in results if r["seed"] == "ensemble"]
        save_json(dest / "ensemble.json", averaged)
        report.update(
            policy=policy,
            paired=paired(rows, policy["selected"]),
            ensemble=summary(averaged, ("baseline", policy["selected"])),
        )
    save_json(dest / "comparison.json", report)
    for m, metrics in report["overall"].items():
        print(m, " ".join(str(round(x, 4)) for x in metrics.values()), flush=True)
    return report


def select():
    cfg = joint.read(CONFIG)
    dest = OUTPUT / "development"
    path = dest / "predictions.json"
    report = joint.read(dest / "comparison.json")
    frozen = joint.read(path)
    if report["prediction_sha256"] != digest(path) or frozen["config"] != cfg:
        raise ValueError("Development predictions changed")
    for key, h in frozen["hashes"].items():
        if digest(Path(key)) != h:
            raise ValueError(f"Checkpoint changed {key}")
    scores = {m: s["visible"] for m, s in report["overall"].items()}
    options = next(iter(next(iter(frozen["records"].values())).values()))
    simple = [m for m, p in options.items() if len(p) == 4]
    policy = dict(
        config=cfg,
        selected=max(scores, key=scores.get),
        automatic=max(("marks", "relative"), key=scores.get),
        coordinates=max(simple, key=scores.get),
        hashes=frozen["hashes"],
        scores=scores,
        development_sha256=digest(path),
    )
    selection = OUTPUT / "selection.json"
    if selection.exists() and joint.read(selection) != policy:
        raise ValueError("Selection already frozen")
    save_json(selection, policy)
    print("Selected", policy["selected"], policy["coordinates"], flush=True)
    return policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "development", "select", "confirm"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.stage == "pilot":
        evaluate("pilot", ("base",))
    elif args.stage == "development":
        evaluate(args.stage)
    else:
        policy = select()
        if args.stage == "confirm":
            evaluate("confirmation", policy=policy)
