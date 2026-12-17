"""Exploratory test of gaps between accepted shoulder retries on the completed confirmation."""

from multiprocessing import get_context
from pathlib import Path
import numpy as np
from confirm_shoulder import CONFIG, ROOT, policy
from elbow_fit import Rig, Target, outline_cost, polish
from skeleton_fit import Surface
from solve_skeleton import alpha, digest


def gaps(flagged, changed):
    """Only revisit failed retries bracketed by successful ones in a flagged interval."""
    for left, right in zip(changed, changed[1:]):
        if right > left + 1 and all(i in flagged for i in range(left + 1, right)):
            yield left, right


def bridge(task):
    name, c = task
    start = c["estimates"]["shoulder"]
    bounds = list(gaps(c["flagged"], start["changed"]))
    if not bounds:
        return name, [], start["guides"]
    rig = Rig(Surface(), (np.array(c["shape"]) - 0.5) / 0.2, c["camera"])
    q = np.array(start["angles"])
    targets = [Target(alpha(ROOT / f"fresh-test/flat/{name}-{i}/base.png")) for i in range(len(q))]
    for a, b in bounds:
        # Keep the twist, which may change independently of the arm.
        q[a + 1 : b, :3] = np.linspace(q[a, :3], q[b, :3], b - a + 1)[1:-1]
    proposal = polish(rig, targets, q)

    def cost(angles):
        return sum(outline_cost(rig, t, p) for t, p in zip(targets, angles, strict=True))

    if cost(proposal) < cost(np.array(start["angles"])):
        return name, bounds, rig.guide(proposal).tolist()
    return name, [], start["guides"]


def run():
    from equipment_fitter.data import save_json
    from measure_consensus import metrics, score
    from measure_palm_anatomy import fresh
    from measure_skeleton import pose
    from report_lookahead import compare
    from train_joint_grip import read

    c = read(ROOT / "tracks.json")
    dest = ROOT / "fresh-test"
    report = read(dest / "comparison.json")
    if (
        c["policy"] != policy()
        or digest(dest / "frames.json") != report["frames_sha256"]
        or digest(ROOT / "tracks.json") != read(dest / "predictions.json")["policy"]["tracks"]
    ):
        raise ValueError("Changed confirmation inputs")
    with get_context("spawn").Pool(4) as pool:
        changed = {name: (bounds, g) for name, bounds, g in pool.map(bridge, c["clips"].items()) if bounds}
    data = fresh(read(CONFIG), ROOT)
    pairs = []
    records = {}
    for row, ref in data[-1]:
        k = row["folder"]
        name, t = k.rsplit("/", 1)[0].rsplit("-", 1)
        if name in changed:
            pairs.append((row, ref))
            p = ref["parts"][0]
            fit = pose(
                changed[name][1][int(t)], c["clips"][name]["neutral"], p["origin"][:2], p["axes"][0][:2]
            )
            records[k] = dict(poses=dict(bridge=fit))
    out = ROOT / "gaps"
    out.mkdir(exist_ok=True)
    stamp = dict(trial=digest(Path(__file__)), exploratory=True, source=report["prediction_sha256"])
    scores = {}
    if pairs:
        subset = score((*data[:-1], pairs), dest, out, records, stamp, methods=("bridge",))
        scores = {r["folder"]: r["bridge"] for r in subset}
    rows = read(dest / "frames.json")
    for r in rows:
        r["bridge"] = scores.get(r["folder"], r["shoulder"])
    result = dict(
        policy=stamp,
        accepted={name: b for name, (b, _) in changed.items()},
        scores=metrics(rows, ("shoulder", "bridge")),
        paired=compare(rows, "shoulder", "bridge"),
    )
    save_json(Path("docs/benchmarks/blender-shoulder-gap.json"), result)
    print(result["scores"])


if __name__ == "__main__":
    run()
