"""Score raw right-hand suggestions against the two 384 px Grip Studio examples."""

import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from PIL import Image

from editor_skeleton import Skeleton
from run_grip_editor import DEMO_MOTIONS, prepared_demos


def rgba(path):
    with Image.open(path) as image:
        return image.convert("RGBA")


def measure(demo):
    neutral = rgba(demo["neutral_path"])
    if neutral.size != (384, 384):
        raise ValueError("This check requires the 384 px editor renders.")
    poses = Skeleton().track(neutral, [rgba(p) for p in demo["paths"]])
    # Score the returned poses directly, before any prefilled marks are applied.
    points = [json.loads((p.parent / "width-landmarks.json").read_text())["grip"] for p in demo["paths"]]
    grip = np.linalg.norm(np.array(points) * neutral.size - [p["point"] for p in poses], axis=1)
    target = np.array([f["guide"]["angle"] for f in demo["manifest"]["frames"]])
    delta = np.array([p["angle"] for p in poses]) - target
    degrees = np.abs(np.degrees(np.arctan2(np.sin(delta), np.cos(delta))))
    threshold = 0.02 * max(neutral.size)
    grip_flags = np.array([p["outside"] or p["gripGap"] > threshold for p in poses])
    angle_flags = np.array([p["weak"] or p["angleGap"] > 15 for p in poses])

    def summary(error, flags, limit):
        return dict(mean=round(float(error.mean()), 3), flagged=int(flags.sum()),
                    above_limit=int((error > limit).sum()), flagged_above_limit=int((flags & (error > limit)).sum()))

    return dict(frames=len(poses), grip_px=summary(grip, grip_flags, threshold),
                direction_deg=summary(degrees, angle_flags, 30))


if __name__ == "__main__":
    demos = prepared_demos()
    print(json.dumps({name: measure(demos[name]) for name in DEMO_MOTIONS}, indent=2))
