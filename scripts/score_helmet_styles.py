"""Measure integer head motion on LPC and The Mana World without target marks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.ndimage import shift

from equipment_fitter.data import frame, rgba
from garment_skeleton import head_shift
from project_garment import project
from score_garment_skeleton import read, metrics, scores

HELMET = "graphics/sprites/equipment/head/desert-helmet"
DIGEST = "b6c39c17258e8d32dca7abacf0632947da521617a9876996716eae19eee5f68f"


def mask(tile):
    return np.asarray(tile.getchannel("A"), dtype=float) / 255


def measure(action, view, ref, body, art, truth):
    motion = head_shift(mask(ref), mask(body))
    source = mask(art)
    prediction = shift(source, motion[::-1], order=0)
    colored = mask(project(ref, body, art, "helmet"))
    y = mask(truth)
    return dict(
        action=action,
        view=view,
        changed=not np.array_equal(source, y),
        iou=dict(copy=metrics(source, y), patch=metrics(prediction, y), color=metrics(colored, y)),
    )


def lpc():
    rows = []
    for group in ("probe", "holdout-barbuta", "holdout-flattop"):
        root = Path("data/lpc-helmet-" + group)
        data = read(root / "dataset.json")
        size = tuple(data["frame_size"])
        for sample in data["samples"]:
            if sample["split"] != "val":
                continue
            base, art = (rgba(root / sample[k]) for k in ("base", "equipment"))
            i = sample["reference_frame"]
            for j in range(len(sample["frames"])):
                if j != i:
                    rows.append(
                        measure(
                            "walk",
                            sample["view"],
                            frame(base, sample, i, size),
                            frame(base, sample, j, size),
                            frame(art, sample, i, size),
                            frame(art, sample, j, size),
                        )
                    )
    return rows


def timed_frames(body, helmet):
    # Repeated equipment cels can span several body frames.
    a, b = [np.cumsum([delay for _, delay, _ in seq]) for seq in (body, helmet)]
    if not len(a) or not len(b) or a[-1] != b[-1] or not set(b).issubset(a):
        raise ValueError("Unaligned body and helmet timelines")
    for start, (_, _, tile) in zip([0, *a[:-1]], body, strict=True):
        yield tile, helmet[np.searchsorted(b, start, side="right")][2]


def mana(file):
    from measure_mana_world_chop_transfer import load_sprite, animation

    config = read(Path("configs/mana-world-chop-transfer.json"))
    cache = Path("data/cache/mana-world") / config["revision"]
    keys = [config["body_xml"], config["body_actions"], "graphics/sprites/model/male.png", HELMET + ".xml"]
    name = HELMET + ".png"
    expected = {k: config["sha256"][k] for k in keys[:3]}
    expected[HELMET + ".xml"] = "4372cfa96975b0bb34a3a7bd7f3bc673ea196ecfce4da7d0eb3e594236252d28"
    expected[name] = DIGEST
    assets = {}
    for k in expected:
        path = file if k == name and file else cache / k
        if path.is_file() or (k == name and file):
            assets[k] = path.read_bytes()
        else:
            url = f'https://raw.githubusercontent.com/{config["repository"]}/{config["revision"]}/{k}'
            with urlopen(url, timeout=30) as resp:
                assets[k] = resp.read()
    hashes = {k: sha256(v).hexdigest() for k, v in assets.items()}
    for k in expected:
        if hashes[k] != expected[k]:
            raise ValueError(k)
    body = load_sprite(assets, *keys[:2])
    helmet = load_sprite(assets, HELMET + ".xml")
    rows = []
    for view in ("down", "up", "left", "right"):
        ref, art = [animation(s, "stand", view, config)[0][2] for s in (body, helmet)]
        for action in ("walk", "attack", "attack_chop", "attack_spear"):
            for tile, truth in timed_frames(*(animation(s, action, view, config) for s in (body, helmet))):
                rows.append(measure(action, view, ref, tile, art, truth))
    return rows, hashes


def summarize(rows):
    return dict(
        all=scores(rows),
        changed=scores([r for r in rows if r["changed"]]),
        actions={
            a: scores([r for r in rows if r["action"] == a]) for a in sorted({r["action"] for r in rows})
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helmet", type=Path, help="Local copy of pinned desert-helmet.png")
    args = parser.parse_args()
    rows, hashes = mana(args.helmet)
    report = dict(lpc=summarize(lpc()), mana=summarize(rows), hashes=hashes)
    print(report)
    Path("docs/benchmarks/helmet-styles.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
