"""Reproduce the worst guarded loss against blend in the hook and sweep replay."""

import json
from pathlib import Path

import numpy as np
from probe_joint_refit import tracks, read, surface
from probe_wrist_paths import estimate
from skeleton_fit import Rig
from wrist_consensus import extend, regularized_path
from wrist_paths import propose, wave


def describe(path, t, q, strong):
    """Recover the generating harmonic from the complete fitted path for inspection."""
    for family, time in (("smooth", t), ("reflected", abs(t))):
        for cycles in np.linspace(0.5, 2, 61):
            phase = time * 2 * np.pi * cycles / (len(t) - 1)
            x = np.column_stack([np.ones(len(t)), np.sin(phase), np.cos(phase)])
            coef = np.linalg.lstsq(x, path, rcond=None)[0]
            if np.allclose(x @ coef, path, atol=1e-10, rtol=0):
                residual = np.degrees(path[strong] - q[strong, 3])
                return dict(
                    family=family,
                    cycles=float(cycles),
                    amplitude_deg=float(np.degrees(np.linalg.norm(coef[1:]))),
                    offset_deg=float(np.degrees(coef[0])),
                    rms_deg=float(np.sqrt(np.mean(residual**2))),
                )
    raise ValueError("Unrecognized path")


def inspect():
    study = "radial"
    replay = read(Path("docs/benchmarks/blender-wrist-consensus.json"))[study]
    worst = replay["versus_blend"]["guarded"]
    frame, design = worst["worst_case"].rsplit("/", 1)
    name, _ = frame.rsplit("-", 1)
    tracks_in, folder, _ = tracks(study)
    clip = estimate(tracks_in[name], name, folder)
    predicted = extend(surface(), clip)
    q = np.array(clip["jerk"]["angles"])
    info = np.array(clip["jerk"]["wrist_information"])
    poses, decision = propose(q, info)
    turn = decision["turn"]
    fitted = regularized_path(q, info, turn)

    # Post hoc 2 x 2 comparison. Vary family and inclusion of the partial
    # observation at the turn independently. Only the fitted roll is supplied.
    observed = info >= 100
    observed[turn] = True
    idx = decision["frames"]
    rig = Rig(surface(), (np.array(clip["shape"]) - 0.5) / 0.2, clip["camera"])
    t = np.arange(len(q)) - turn
    _, smooth = wave(t, q[:, 3], info >= 100)
    fits = {k: describe(path, t, q, info >= 100) for k, path in (("smooth", smooth), ("ridge", fitted))}
    rolls = {}
    for label, timeline, pose in zip(("smooth", "reflected"), (t, abs(t)), poses, strict=True):
        _, anchored = wave(timeline, q[:, 3], observed)
        for key, path in [(f"half_{label}", pose[:, 3]), (f"anchored_{label}", anchored)]:
            test = q.copy()
            test[idx, 3] = 0.5 * (q[idx, 3] + path[idx])
            predicted["guides"][key] = rig.guide(test).tolist()
            rolls[key] = test[:, 3]

    from score_joint_refit import study_data, score, banks

    banks.initialize()
    tasks, _ = study_data(study, {k: predicted if k == name else None for k in tracks_in}, {})
    (task,) = [task for task in tasks if task[-2] is predicted and task[-1][0]["name"] == design]
    rows = {r["folder"]: r for r in score(task)}
    case = rows[worst["worst_case"]]
    if case["guarded"]["visible"] - case["blend"]["visible"] != worst["worst"]:
        raise ValueError("Worst case score changed")
    truth = read(Path("configs/blender-palm-radial.json"))["wrist"][name.split("/")[-1]]
    result = []
    for i in idx:
        row = rows[f"{name}-{i}/{design}"]
        result.append(
            dict(
                frame=i,
                sensitivity=float(info[i]),
                roll_deg={
                    k: float(np.degrees(v[i]))
                    for k, v in dict(
                        target=truth,
                        jerk=q[:, 3],
                        smooth=poses[0][:, 3],
                        reflected=poses[1][:, 3],
                        penalized=fitted,
                        **rolls,
                    ).items()
                },
                visible={m: row[m]["visible"] for m in predicted["guides"]},
                direction_deg={m: row[m]["degrees"] for m in predicted["guides"]},
            )
        )
    return dict(case=worst["worst_case"], decision=decision, fits=fits, frames=result)


if __name__ == "__main__":
    report = inspect()
    Path("docs/benchmarks/blender-wrist-gap.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
