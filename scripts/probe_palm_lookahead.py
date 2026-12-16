"""Post hoc component swaps on the frozen hidden frames. No additional fitting."""

from pathlib import Path
import numpy as np
import torch

from measure_consensus import score
from measure_palm_anatomy import fresh, digest
import measure_lookahead as trial
import palm_lookahead as look
from train_joint_grip import read

METHODS = ("angle_only", "grip_only", "keep_grip", "forward_grip", "equal_grip")


def swaps(poses):
    cut, full = np.asarray(poses["cut"]), np.asarray(poses["lookahead"])
    angle = cut.copy()
    angle[2:4] = full[2:4] * (np.linalg.norm(cut[2:4]) / np.linalg.norm(full[2:4]))
    return dict(
        angle_only=angle.tolist(),
        grip_only=[*full[:2], *cut[2:]],
        keep_grip=[*cut[:2], *full[2:]],
        forward_grip=[*poses["paired"][:2], *full[2:]],
        equal_grip=[*poses["equal"][:2], *full[2:]],
    )


def run():
    data = fresh(read(look.CONFIG), look.OUTPUT)
    source = look.OUTPUT / "hidden"
    path = source / "predictions.json"
    if digest(path) != read(source / "comparison.json")["prediction_sha256"]:
        raise ValueError("Changed hidden predictions")
    records = {k: dict(poses=swaps(v["poses"])) for k, v in read(path)["records"].items()}
    subset = (*data[:-1], [(r, ref) for r, ref in data[-1] if r["folder"] in records])
    dest = look.OUTPUT / "swaps"
    dest.mkdir(parents=True, exist_ok=True)
    policy = dict(**trial.protocol(), source=digest(path), swaps=digest(Path(__file__)))
    score(subset, look.OUTPUT / "fresh-test", dest, records, policy, methods=METHODS)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
