"""Audit the new clip scores, architecture controls and exported layers."""

from pathlib import Path
from statistics import mean

import numpy as np

from equipment_fitter.data import save_json
import measure_orientation_banks as banks
from measure_consensus import metrics
from measure_context import METHODS, SOURCES
from measure_palm_anatomy import digest
from palm_context import OUTPUT, load
import palm_residual as prior
from refine_palm import projected_guide, two_mark_source
from report_consensus import changes, coverage
from report_residual import audit_inputs
from train_joint_grip import image, read


def replay():
    """Compare actual PNGs from the two command runs, including their worst regressions."""
    result = {}
    for style in ("flat", "hard-edge"):
        rows = []
        for path in sorted((OUTPUT / "replay/cli" / style).rglob("placements.json")):
            old = prior.OUTPUT / path.relative_to(OUTPUT)
            current = read(path)
            if read(old)["art"] != current["art"]:
                raise ValueError("Changed replay artwork")
            for a, b in zip(read(old)["frames"], current["frames"], strict=True):
                if a["frame"] != b["frame"]:
                    raise ValueError("Mismatched replay frames")
                target = Path(b["frame"]).parent / Path(current["art"]).parent.name
                visible = banks.visible_target(image(target / "unoccluded.png"), image(target / "matte.png"))
                rows.append(
                    dict(
                        frame=b["frame"],
                        review=b["review"],
                        residual=banks.silhouette_iou(image(old.parent / a["layer"]), visible),
                        context=banks.silhouette_iou(image(path.parent / b["layer"]), visible),
                    )
                )
        result[style] = dict(
            layers=len(rows), misses=[r for r in rows if min(r["residual"], r["context"]) == 0]
        )
        for k, output in (("residual", prior.OUTPUT), ("context", OUTPUT)):
            values = [r[k] for r in rows]
            saved = read(output / "replay/cli.json")[style]
            if len(values) != saved["n"] or mean(values) != saved["visible"]:
                raise ValueError("Changed replay scores")
            result[style][k] = dict(
                visible=mean(values), zero=values.count(0), below_10=sum(v < 0.1 for v in values)
            )
        previous_if_flagged = [r["residual" if r["review"] else "context"] for r in rows]
        result[style]["previous_if_flagged"] = dict(
            visible=mean(previous_if_flagged),
            zero=previous_if_flagged.count(0),
            below_10=sum(v < 0.1 for v in previous_if_flagged),
        )
    return result


def compare(rows):
    return {
        k: {key: s[key] for key in ("visible", "zero", "below_10", "grip_px", "degrees")}
        for k, s in metrics(rows, METHODS).items()
    }


def export_differences(path, records, method, subdir):
    """Re-render the frozen transforms and compare thresholded PNGs pixel by pixel."""
    banks.initialize()
    differences = {}
    seen = set()
    for file in sorted((path / subdir).rglob("placements.json")):
        clip = read(file)
        art = image(Path(clip["art"]))
        category = clip["category"]
        grip = clip["reference_grip"]
        source = two_mark_source(dict(origin=grip, axes=[np.subtract(clip["reference_endpoint"], grip)]))
        for item in clip["frames"]:
            frame = Path(item["frame"])
            key = str(frame.relative_to(path / "flat").parent / Path(clip["art"]).parent.name)
            seen.add(key)
            pose = records[key]["poses"][method]
            layer = banks.affine_fit(art, source, projected_guide(pose))
            expected = banks.apply_visibility(
                banks.visibility,
                image(frame),
                layer,
                category,
                banks.CPU,
                banks.thresholds[category]["threshold"],
            )
            actual = image(file.parent / item["layer"])
            count = np.count_nonzero(
                (np.asarray(expected)[:, :, 3] >= 128) != (np.asarray(actual)[:, :, 3] >= 128)
            )
            if count:
                differences[key] = int(count)
    if seen != {k for k in records if k.startswith("fresh-0/")}:
        raise ValueError("Incomplete export check")
    return differences


def forecasts(path, rows, records, curved):
    replayed = read(path / "forecast-check.json")
    poses = read(path / "forecast-poses.json")
    by_key = {r["folder"]: r for r in replayed}
    expected = {key for key, item in records.items() if item["arc_applied"]}
    if set(by_key) != expected or set(poses) != expected or len(by_key) != len(replayed):
        raise ValueError("Incomplete forecast check")
    full = []
    for r in rows:
        key = r["folder"]
        if key in expected and by_key[key]["forecast"] != r["context"]:
            raise ValueError("Forecast replay mismatch")
        full.append(dict(direct=by_key[key]["direct"] if key in expected else r["context"]))
    result = dict(without_forecasts=metrics(full, ("direct",))["direct"], groups={})
    for name, flag in (("linear", False), ("quadratic", True)):
        subset = [r for r in replayed if (r["motion"] in curved) == flag]
        if subset:
            result["groups"][name] = dict(layers=len(subset), scores=metrics(subset, ("forecast", "direct")))
    result["cases"] = [
        dict(folder=r["folder"], forecast=r["forecast"]["visible"], direct=r["direct"]["visible"])
        for r in replayed
    ]
    return result


def report():
    path = OUTPUT / "fresh-test"
    test = read(path / "comparison.json")
    saved = read(path / "predictions.json")
    records = saved["records"]
    hashes = {}
    model = load(hashes)
    prior.load(hashes)
    if (
        digest(path / "predictions.json") != test["prediction_sha256"]
        or digest(path / "frames.json") != test["frames_sha256"]
        or any(saved["policy"][k] != v for k, v in model["meta"].items())
        or not hashes.items() <= saved["policy"]["hashes"].items()
    ):
        raise ValueError("Changed benchmark")
    rows = read(path / "frames.json")
    if (
        sorted(r["folder"] for r in rows) != sorted(records)
        or test["scores"] != metrics(rows, METHODS)
        or any(
            v["arc_applied"] and any(v["poses"][k] != v["poses"]["residual"] for k in METHODS)
            for v in records.values()
        )
    ):
        raise ValueError("Incomplete results or changed forecasts")
    curved = model["meta"]["config"]["controls"]
    result = dict(
        training=read(OUTPUT / "training.json"),
        test=test,
        silhouettes=audit_inputs(SOURCES, OUTPUT),
        replay=replay(),
        forecasts=forecasts(path, rows, records, curved),
        review=coverage(rows, records, "context"),
        paired={k: changes(rows, k, "context") for k in METHODS if k != "context"},
        paths={
            name: compare([r for r in rows if (r["motion"] in curved) == flag])
            for name, flag in (("linear", False), ("quadratic", True))
        },
        previous_if_flagged=metrics(
            [{"mix": r["residual" if records[r["folder"]]["review"] else "context"]} for r in rows], ("mix",)
        )["mix"],
    )
    result["threshold_crossings"] = {
        k: dict(
            recovered=sum(r["residual"]["visible"] < 0.1 <= r[k]["visible"] for r in rows),
            lost=sum(r[k]["visible"] < 0.1 <= r["residual"]["visible"] for r in rows),
        )
        for k in METHODS[1:]
    }
    for field in ("view", "body", "motion", "category"):
        result[field] = {
            label: compare([r for r in rows if r[field] == label])
            for label in sorted({r[field] for r in rows})
        }
    result["misses"] = [
        dict(
            folder=r["folder"],
            review=records[r["folder"]]["review"],
            scores={k: r[k]["visible"] for k in METHODS},
        )
        for r in rows
        if any(r[k]["visible"] == 0 for k in METHODS)
    ]
    result["shared_replay"] = read(OUTPUT / "replay/cli-shared.json")
    for method, subdir in (("context", "cli"), ("shared", "cli-shared")):
        cli = read(path / f"{subdir}.json")["flat"]
        first = [r[method]["visible"] for r in rows if r["body"] == "fresh-0"]
        if (
            cli["n"] != len(first)
            or abs(cli["visible"] - mean(first)) > 0.0001
            or cli["zero"] != first.count(0)
        ):
            raise ValueError("Clip exports differ from benchmark")
        result[subdir] = dict(
            **cli,
            benchmark=mean(first),
            within_transform_tolerance=cli["max_transform_difference"] <= 0.001,
            different_pixels=export_differences(path, records, method, subdir),
        )
        if not result[subdir]["within_transform_tolerance"]:
            print("Transform tolerance exceeded", result[subdir])
    save_json(Path("docs/benchmarks/blender-palm-context.json"), result)


if __name__ == "__main__":
    report()
