"""Fit Grip Studio's right-hand track from bare alpha only, independently of the editor marks."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import threading

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "runs/blender-skeleton"
SIZE = 576


def available():
    return (
        find_spec("scipy") is not None
        and (ROOT / "edges.so").is_file()
        and all((ROOT / "model" / f"{i}.npz").is_file() for i in range(81))
    )


def prepare(image):
    """Pad before resizing so a rectangular sprite keeps its proportions."""
    side = max(image.size)
    alpha = image.getchannel("A")
    lo, hi = alpha.getextrema()
    if lo >= 128 or hi < 128:
        raise ValueError("Use bare characters with visible bodies and transparent backgrounds.")
    pad = np.array([(side - d) // 2 for d in image.size])
    canvas = Image.new("L", (side, side))
    canvas.paste(alpha, tuple(map(int, pad)))
    return np.asarray(canvas.resize((SIZE, SIZE), Image.Resampling.BILINEAR)), pad


def projection(guide):
    """Image direction, foreshortening and unsigned blade width with a thickness floor."""
    axes = np.array(guide[1:], dtype=float)
    axes /= np.maximum(1e-8, np.linalg.norm(axes, axis=1, keepdims=True))
    x, y = axes[0, :2]
    angle = np.arctan2(y, x)
    normal = np.array([-np.sin(angle), np.cos(angle)])
    width = np.hypot(axes[1, :2] @ normal, 0.21 * (axes[2, :2] @ normal))
    return angle, max(0.005, np.hypot(x, y)), max(0.05, width)


def suggestions(neutral, fitted, alternate, joints, size, pad):
    """Return motion in native pixels. Review flags are heuristics, not probabilities."""
    scale = max(size) / SIZE
    _, length0, width0 = projection(neutral)
    result = []
    for guide, other, bones, info in zip(
        fitted["guides"], alternate["guides"], joints, fitted["wrist_information"], strict=True
    ):
        angle, length, width = projection(guide)
        difference = angle - projection(other)[0]
        gap = float(abs(np.degrees(np.arctan2(np.sin(difference), np.cos(difference)))))
        point = np.array(guide[0][:2]) * scale - pad
        shift = float(np.linalg.norm(np.subtract(guide[0][:2], other[0][:2])) * scale)
        outside = bool(np.any(point < 0) or np.any(point >= size))
        result.append(
            dict(
                point=point.tolist(),
                angle=float(angle),
                length=float(length / length0),
                width=float(width / width0),
                arm=(bones * scale - pad).tolist(),
                gripGap=shift,
                angleGap=gap,
                weak=bool(info < 100),
                outside=outside,
            )
        )
    return result


def fit(neutral, frames, size, pad):
    import skeleton_fit as solver
    import elbow_fit
    import shoulder_fit
    import joint_refit

    solver.ROOT = ROOT
    surface = solver.Surface()
    clip = solver.solve(surface, neutral, frames)
    poses = elbow_fit.fit(surface, clip, frames)
    poses["estimates"]["shoulder"] = shoulder_fit.fit(
        surface, clip, frames, poses["estimates"]["local"], poses["costs"]
    )
    clip["flagged"] = shoulder_fit.flagged(poses["costs"]).tolist()
    clip["estimates"].update(poses["estimates"])
    fitted = joint_refit.fit(surface, clip, frames, method="jerk")
    rig = solver.Rig(surface, (np.array(clip["shape"]) - 0.5) / 0.2, clip["camera"])
    # The upper arm, forearm and wrist pivots in export_skeleton.BONES.
    tr = solver.transforms(rig.points, np.array(fitted["angles"]))[:, 2:5]
    pivots = rig.points[-16:-5][2:5]
    xyz = np.einsum("ntij,tj->nti", tr[:, :, :, :3], pivots) + tr[:, :, :, 3]
    arm = xyz @ rig.matrix.T + rig.offset
    return suggestions(clip["neutral"], fitted, clip["estimates"]["regularized"], arm, size, pad)


class Skeleton:
    """Serialize CPU fits. Keep the last track for reuse with another item in this session."""

    def __init__(self):
        self.lock = threading.Lock()
        self.last = None
        self.available = available()

    def track(self, reference, images):
        if not self.available:
            raise RuntimeError(
                "Skeleton fitting needs SciPy, the MakeHuman templates and edges.so. See docs/GRIP-EDITOR.md."
            )
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Another skeleton fit is running. Please wait for it to finish.")
        try:
            neutral, pad = prepare(reference)
            frames = [prepare(im)[0] for im in images]
            digest = sha256(neutral)
            for frame in frames:
                digest.update(frame)
            key = reference.size, digest.digest()
            if self.last is None or self.last[0] != key:
                try:
                    result = fit(neutral, frames, reference.size, pad)
                    json.dumps(result, allow_nan=False)
                except (ValueError, ArithmeticError, np.linalg.LinAlgError, IndexError) as error:
                    raise ValueError(
                        "Could not fit these silhouettes. Check the neutral pose and frame order."
                    ) from error
                except OSError as error:
                    raise RuntimeError(
                        "Could not load the skeleton templates or native contour library."
                    ) from error
                self.last = key, result
            return self.last[1]
        finally:
            self.lock.release()
