"""Rescore changed clips and reuse the verified local result for unchanged clips."""

from pathlib import Path
import torch

from equipment_fitter.data import save_json
from measure_consensus import metrics, score
from measure_skeleton import pose
from report_elbow import ROOT, STUDIES, inputs, audit, trial, read, digest, compare
from solve_shoulder import policy, shoulder_fit


def run(study):
    original = audit(study)
    path = ROOT / f"{study}-shoulder.json"
    frozen = read(path)
    base = read(inputs(study)[0])["clips"]
    new = read(ROOT / f"{study}.json")["clips"]
    if frozen["policy"] != policy(study) or set(frozen["clips"]) != set(base):
        raise ValueError("Shoulder fit changed")
    dataset = trial.dataset(study)
    poses = {}
    records = {}
    pairs = []
    for row, ref in dataset[-1]:
        k = row["folder"]
        name, t = k.rsplit("/", 1)[0].rsplit("-", 1)
        fit = frozen["clips"][name]
        if not fit["changed"]:
            if fit["guides"] != new[name]["estimates"]["local"]["guides"]:
                raise ValueError("Unmarked pose change")
            continue
        p = ref["parts"][0]
        fitted = pose(fit["guides"][int(t)], base[name]["neutral"], p["origin"][:2], p["axes"][0][:2])
        records[k] = dict(poses=dict(shoulder=fitted))
        pairs.append((row, ref))
    dest = ROOT / (study + "-shoulder")
    dest.mkdir(exist_ok=True)
    source = dict(
        tracks=digest(path), source=original["test"]["prediction_sha256"], trial=digest(Path(__file__))
    )
    if pairs:
        subset = score(
            (*dataset[:-1], pairs), inputs(study)[1].parent, dest, records, source, methods=("shoulder",)
        )
        poses = {r["folder"]: r["shoulder"] for r in subset}
    rows = read(ROOT / study / "frames.json")
    for r in rows:
        r["shoulder"] = poses.get(r["folder"], r["local"])
    save_json(dest / "all.json", rows)
    return dict(
        exploratory=True,
        policy=frozen["policy"] | source,
        changed_layers=len(pairs),
        frames=digest(dest / "all.json"),
        layers=len(rows),
        flagged=sum(len(shoulder_fit.flagged(c["costs"])) for c in new.values()),
        restarts=sum(len(c["changed"]) for c in frozen["clips"].values()),
        scores=metrics(rows, ("local", "shoulder")),
        compared=compare(rows, "local", "shoulder"),
        groups={
            group: metrics([r for r in rows if group in (r["motion"], r["view"])], ("local", "shoulder"))
            for group in sorted({v for r in rows for v in (r["motion"], r["view"])})
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    summary = {}
    for s in reversed(STUDIES):
        summary[s] = run(s)
        print(s, summary[s]["scores"]["shoulder"], flush=True)
    save_json(Path("docs/benchmarks/blender-elbow-shoulder.json"), summary)
