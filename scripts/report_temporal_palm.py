"""Summarize paired results by clip, dynamics and repeated silhouette."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from equipment_fitter.data import save_json
from measure_palm_anatomy import digest
from measure_temporal_palm import STYLES, CONTROLS, FUSED
import palm_projection as previous
from temporal_palm import OUTPUT
import train_joint_grip as joint


def compare(rows, a, b):
    clips = defaultdict(list)
    frames = defaultdict(list)
    for r in rows:
        gain = r[b]["visible"] - r[a]["visible"]
        clips[r["body"], r["view"], r["motion"]].append(gain)
        frames[r["body"], r["view"], r["pose"]].append(gain)

    def paired(groups):
        scores = {g: mean(v) for g, v in groups.items()}
        worst = min(scores, key=scores.get)
        return dict(
            n=len(groups),
            better=sum(x > 0 for x in scores.values()),
            worse=sum(x < 0 for x in scores.values()),
            mean=mean(scores.values()),
            worst=worst,
            change=scores[worst],
        )

    return dict(clips=paired(clips), frames=paired(frames))


def rotation_errors(points, truth):
    def changes(v):
        angles = np.arctan2(v[:, 1], v[:, 0])
        return np.diff(angles)

    delta = changes(points) - changes(truth)
    return np.abs(np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))))


def dynamics(rows, records, target, root):
    clips = defaultdict(list)
    for r in rows:
        if r["category"] == "sword":
            clips[r["body"], r["view"], r["motion"]].append(r)
    repeated = []
    steps = defaultdict(list)
    for clip in clips.values():
        keys = [r["folder"] for r in sorted(clip, key=lambda r: int(r["pose"].split("-")[-1]))]
        axes = np.asarray([target[k]["axes"][0][:2] for k in keys])
        for method in next(iter(records.values())):
            points = np.asarray([records[k][method][2:4] for k in keys])
            steps[method].extend(rotation_errors(points, axes).tolist())
        groups = defaultdict(list)
        for k in keys:
            image = joint.image((root / k).parent / "base.png")
            groups[sha256(joint.image_channels(image).tobytes()).digest()].append(k)
        for group in groups.values():
            # Exclude intentional holds with identical labels.
            a = [target[k]["axes"][0][:2] for k in group]
            if len(group) > 1 and np.max(np.ptp(a, axis=0)) > 0.01:
                repeated.extend(group)
    ambiguous = set(repeated)
    subset = [r for r in rows if r["folder"] in ambiguous]
    return dict(
        transitions=len(next(iter(steps.values()))),
        turn_mae={k: mean(v) for k, v in steps.items()},
        ambiguous_frames=len(subset),
        ambiguous_degrees={m: mean(r[m]["degrees"] for r in subset) for m in FUSED} if subset else {},
    )


def report(stage, policy):
    dest = OUTPUT / stage
    report = joint.read(dest / "comparison.json")
    path = dest / "predictions.json"
    frozen = joint.read(path)
    if report["prediction_sha256"] != digest(path) or frozen["hashes"] != policy["hashes"]:
        raise ValueError("Predictions or checkpoints changed")
    if stage == "confirmation" and frozen["policy"] != policy:
        raise ValueError("Changed model selection")
    if stage == "development" and digest(path) != policy["development_sha256"]:
        raise ValueError("Changed development")
    root = (OUTPUT if stage == "confirmation" else previous.OUTPUT) / "fresh"
    truth = {
        r["folder"]: r["parts"][0] for r in joint.read(root / "frames.json")["frames"] if not r["reference"]
    }
    all_rows = joint.read(dest / "frames.json")
    selected = policy["selected"]
    if len(all_rows) != report["observations"]:
        raise ValueError("Incomplete frames")
    result = dict(prediction_sha256=digest(path), observations=len(all_rows), overall=report["overall"])
    for style in STYLES:
        rows = [r for r in all_rows if r["style"] == style]
        if set(truth) != {r["folder"] for r in rows} or len(rows) != len(truth):
            raise ValueError("Missing or repeated frames")
        s = dict(
            summary=report["style"][style],
            dynamics=dynamics(
                rows, frozen["records"][style], truth, root if style == "studio" else dest / "flat"
            ),
            versus_legacy=compare(rows, "legacy", selected),
            versus_independent=compare(rows, "independent", selected),
        )
        for method in (*FUSED, *CONTROLS):
            if mean(r[method]["visible"] for r in rows) != s["summary"][method]["visible"]:
                raise ValueError("Stored frame score changed")
        for field in ("motion", "view", "body", "category"):
            s[field] = {
                key: {m: mean(r[m]["visible"] for r in rows if r[field] == key) for m in (*CONTROLS, *FUSED)}
                for key in sorted({r[field] for r in rows})
            }
        s["below_10_percent"] = {m: sum(r[m]["visible"] < 0.1 for r in rows) for m in FUSED}
        result[style] = s
    return result


if __name__ == "__main__":
    policy = joint.read(OUTPUT / "selection.json")
    result = {stage: report(stage, policy) for stage in ("development", "confirmation")}
    result["selection"] = policy
    result["cli"] = {s: joint.read(OUTPUT / s / "cli.json") for s in ("replay", "confirmation")}
    anchors = joint.read(OUTPUT / "confirmation/anchors.json")
    result["assisted"] = {k: anchors[k] for k in ("summary", "n")}
    save_json(Path("docs/benchmarks/blender-palm-temporal.json"), result)
