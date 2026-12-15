"""Freeze registration alternatives before scoring Mana World equipment transfers."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

from donor_registration import register
from equipment_fitter.data import rgba, save_json
from equipment_fitter.rigid_motion import pose_layer, visible_pixels
from measure_lpc_tool_swing import fit_silhouette, tile
from measure_mana_world_chop_transfer import animation, load_sources, load_sprite
from measure_mpfb_equipment_variations import silhouette_iou

OUTPUT = Path("runs/mana-world-donor-plateaus")
CONFIG = Path("configs/mana-world-donor-plateaus.json")
DATA = Path("data/mana-world-authored-training")
BANK = Path("runs/mana-world-placement-stages/candidate-bank.json")
METHODS = ("original", "first", "middle", "plateau")


def read(path):
    return json.loads(Path(path).read_text())


def validation():
    bank = read(BANK)
    manifest = DATA / "dataset.json"
    if sha256(manifest.read_bytes()).hexdigest() != bank["dataset_manifest_sha256"]:
        raise ValueError("Unexpected validation manifest")
    donors = {
        (c["item"], c["action"], c["view"], f["phase"]): (c["folder"], i)
        for c in read(manifest)["clips"]
        if c["split"] == "train"
        for i, f in enumerate(c["frames"])
    }
    tracks = {}
    for r in bank["corpus"]:
        if r["split"] != "validation":
            continue
        key = (r["donor"], r["action"], r["view"], r["phase"])
        if key not in tracks:
            folder, index = donors[key]
            reference = rgba(DATA / folder / "reference.png")
            target = tile(rgba(DATA / folder / "target.png"), index, 0, r["size"])
            tracks[key] = register(reference, target, r["grip"])
        yield dict(
            split="validation",
            item=r["item"],
            action=r["action"],
            view=r["view"],
            phase=r["phase"],
            donor=r["donor"],
            track=tracks[key],
            grip=r["grip"],
            delta=[0, 0],
            original=r["candidates"]["local"][0],
            folder=r["folder"],
            index=r["index"],
        )


def transfers(cfg, parent, assets, skipped):
    def sprite(item):
        return load_sprite(assets, f'{parent["weapon_folder"]}/{item}.xml')

    body = load_sprite(assets, parent["body_xml"], parent["body_actions"])
    donor = parent["donor"]
    source = sprite(donor)
    for split, items, actions in (
        ("chop", parent["test_items"], [parent["same_action"]]),
        ("additional", cfg["extra_items"], cfg["extra_actions"]),
    ):
        for view in parent["views"]:
            ref = animation(source, "stand", view, parent)[0][2]
            pivot = parent["reference_grip_px"][donor][view] if split == "chop" else cfg["extra_grip"]
            for action in actions:
                frames = animation(source, action, view, parent)
                timing = [f[1] for f in animation(body, action, view, parent)]
                if [f[1] for f in frames] != timing:
                    raise ValueError("Unexpected donor timing")
                tracks = []
                for _, _, target in frames:
                    if not visible_pixels(target).any():
                        raise ValueError("Empty donor")
                    old = fit_silhouette([("stand", ref)], target, np.ones(target.size[::-1], bool), pivot)
                    tracks.append((old["pose"], register(ref, target, pivot)))
                for item in items:
                    dest = sprite(item)
                    if dest[2].find(f"./action[@name='{action}']/animation[@direction='{view}']") is None:
                        skipped.append([item, view, action, "missing action"])
                        continue
                    art = animation(dest, "stand", view, parent)[0][2]
                    if not visible_pixels(art).any():
                        skipped.append([item, view, action, "empty reference"])
                        continue
                    grip = parent["reference_grip_px"][item][view] if split == "chop" else cfg["extra_grip"]
                    for phase, (original, track) in enumerate(tracks):
                        yield dict(
                            split=split,
                            item=item,
                            action=action,
                            view=view,
                            phase=phase,
                            donor=donor,
                            grip=grip,
                            delta=[a - b for a, b in zip(pivot, grip)],
                            original=original,
                            track=track,
                            delay=timing[phase],
                        )


def freeze():
    cfg = read(CONFIG)
    parent = read(cfg["parent"])
    assets = load_sources(
        {**parent, "sha256": {**parent["sha256"], **cfg["sha256"]}}, Path("data/cache/mana-world"), False
    )
    skipped = []
    rows = []
    for group in (transfers(cfg, parent, assets, skipped), validation()):
        for r in group:
            t = r["track"]
            r["poses"] = {}
            for name, pose in zip(METHODS, (r["original"], t["first"], t["middle"], t["pose"]), strict=True):
                x, y, a = pose
                r["poses"][name] = [x + r["delta"][0], y + r["delta"][1], a]
            rows.append(r)
        print(f"Prepared {len(rows)} transfers", flush=True)
    save_json(OUTPUT / "tracks.json", {"rows": rows, "skipped": skipped})
    return parent, assets


def summarize(rows):
    return {
        "frames": len(rows),
        "empty_targets": sum(r["empty"] for r in rows),
        "tied": sum(r["tied"] for r in rows),
        "multiple_peaks": sum(r["peaks"] > 1 for r in rows),
        "improved": sum(r["plateau"] > r["original"] for r in rows),
        "worse": sum(r["plateau"] < r["original"] for r in rows),
        **{name: mean(r[name] for r in rows) for name in (*METHODS, "best_tied_oracle")},
    }


def score(parent, assets):
    path = OUTPUT / "tracks.json"
    frozen = read(path)
    rows = []
    for r in frozen["rows"]:
        if r["split"] == "validation":
            folder = DATA / r["folder"]
            ref = rgba(folder / "reference.png")
            target = tile(rgba(folder / "target.png"), r["index"], 0, parent["canvas"])
        else:
            sprite = load_sprite(assets, f'{parent["weapon_folder"]}/{r["item"]}.xml')
            ref = animation(sprite, "stand", r["view"], parent)[0][2]
            _, delay, target = animation(sprite, r["action"], r["view"], parent)[r["phase"]]
            if delay != r["delay"]:
                raise ValueError(f"Timing mismatch at {r['item']} {r['action']}")

        scores = {
            name: silhouette_iou(pose_layer(ref, r["grip"], pose), target)
            for name, pose in r["poses"].items()
        }
        # Only after all four decisions are frozen, measure the opportunity among tied poses.
        dx, dy = r["delta"]
        candidates = []
        for peak in r["track"]["peaks"]:
            x, y, _ = peak["pose"]
            for offset in range(peak["count"]):
                angle = (peak["start"] + offset + 180) % 360 - 180
                candidates.append([x + dx, y + dy, angle])
        if len(candidates) != r["track"]["ties"] or any(
            r["poses"][name] not in candidates for name in ("first", "middle", "plateau")
        ):
            raise ValueError("Incomplete donor peak list")
        scores["best_tied_oracle"] = max(
            silhouette_iou(pose_layer(ref, r["grip"], pose), target) for pose in candidates
        )
        rows.append(
            {
                **{k: r[k] for k in ("split", "item", "action", "view", "phase")},
                "empty": not visible_pixels(target).any(),
                "tied": r["track"]["ties"] > 1,
                "peaks": len(r["track"]["peaks"]),
                **scores,
            }
        )
    report = {
        "tracks_sha256": sha256(path.read_bytes()).hexdigest(),
        "revision": parent["revision"],
        "config_sha256": sha256(CONFIG.read_bytes()).hexdigest(),
        "skipped": frozen["skipped"],
    }
    for split in ("validation", "chop", "additional"):
        group = [r for r in rows if r["split"] == split]
        report[split] = {"overall": summarize(group)}
        if any(r["empty"] for r in group):
            report[split]["nonempty"] = summarize([r for r in group if not r["empty"]])
        for key in ("action", "item"):
            report[split][key] = {
                value: summarize([r for r in group if r[key] == value])
                for value in sorted({r[key] for r in group})
            }
    valid = report["validation"]["action"]
    extra = report["additional"]["overall"]
    report["passes"] = (
        all(r["plateau"] >= r["original"] for r in valid.values()) and extra["plateau"] > extra["original"]
    )
    save_json(OUTPUT / "scores.json", rows)
    save_json(OUTPUT / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    score(*freeze())
