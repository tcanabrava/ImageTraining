"""Exploratory replay with the previous shoulder gap rule and frozen weapon meshes."""

from multiprocessing import get_context
from pathlib import Path

import probe_shoulder_gap as gap


def run():
    # Keep solver workers on the original import path, before loading inference libraries.
    import torch
    from equipment_fitter.data import save_json
    import measure_depth as trial
    from measure_depth import ROOT, banks, digest, read, shoulder

    torch.set_num_threads(1)
    report = read(Path("docs/benchmarks/blender-shoulder-gap.json"))
    saved = read(shoulder.ROOT / "tracks.json")
    if saved["policy"] != shoulder.policy() or report["policy"]["trial"] != digest(Path(gap.__file__)):
        raise ValueError("Shoulder solver changed")
    with get_context("spawn").Pool(4) as pool:
        changed = {k: g for k, b, g in pool.map(gap.bridge, saved["clips"].items()) if b}
    if set(changed) != set(report["accepted"]):
        raise ValueError("Changed intervals")
    guides = ROOT / "gap-guides.json"
    save_json(guides, changed)
    changed = read(guides)
    result = dict(
        guides=digest(guides),
        exploratory=True,
        script=digest(Path(__file__)),
        gap=report["policy"],
        tracks=digest(shoulder.ROOT / "tracks.json"),
    )
    with get_context("spawn").Pool(7, initializer=banks.initialize) as pool:
        for study in ("shoulder", "designs"):
            dest = ROOT / study
            test = read(Path(f"docs/benchmarks/blender-depth-{study}.json"))
            if (
                test["predictions"] != digest(dest / "predictions.json")
                or test["frames"] != digest(dest / "frames.json")
                or test["policy"]["solver"] != digest(Path(trial.depth.__file__))
                or test["policy"]["script"] != digest(Path(trial.__file__))
            ):
                raise ValueError("Changed renderer")
            frozen = read(dest / "predictions.json")
            data = trial.dataset(study)
            tasks = []
            for row, _ in data[-1]:
                key = row["folder"]
                name, t = key.rsplit("/", 1)[0].rsplit("-", 1)
                if name not in changed:
                    continue
                item = frozen["records"][key]
                ref = frozen["refs"][item["ref"]]
                item["guide"] = changed[name][int(t)]
                item["pose"] = trial.pose(item["guide"], ref["neutral"], ref["origin"], ref["axis"])
                tasks.append((data[0], shoulder.ROOT / "fresh-test/flat", row, item, ref))
            updates = {r["folder"]: r for r, *_ in pool.imap(trial.evaluate, tasks, chunksize=4)}
            rows = [updates.get(r["folder"], r) for r in read(dest / "frames.json")]
            save_json(dest / "gap.json", rows)
            summary = trial.summarize(rows)
            if study == "shoulder":
                old = {r["folder"]: r["bridge"] for r in read(shoulder.ROOT / "gaps/frames.json")}
                if set(updates) != set(old):
                    raise ValueError("Different replay layers")
                result["replay"] = dict(
                    layers=len(old),
                    changed=sum(old[k]["visible"] != r["affine"]["visible"] for k, r in updates.items()),
                    visible_delta=summary["scores"]["affine"]["visible"]
                    - report["scores"]["bridge"]["visible"],
                )
            result[study] = dict(
                frames=digest(dest / "gap.json"),
                original=test["predictions"],
                layers=len(rows),
                scores=summary["scores"],
                paired=summary["paired"]["affine"],
            )
            print(study, summary["scores"], flush=True)
    save_json(Path("docs/benchmarks/blender-depth-gap.json"), result)


if __name__ == "__main__":
    run()
