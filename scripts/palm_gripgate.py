"""Refine only the position of a two-way palm fit, using evidence from one clip."""

from pathlib import Path
import numpy as np
import torch

from measure_palm_anatomy import digest
from palm_consensus import Trust
import palm_context as ctx
import palm_lookahead as look
import palm_residual as ridge
from train_joint_grip import read

OUTPUT = Path("runs/blender-palm-gripgate")
CONFIG = Path("configs/blender-palm-gripgate.json")
MODEL = OUTPUT / "position.pt"
METHODS = ("lookahead", "forward", "gate", "static", "grip_residual", "geometry")


def describe(f, b, fused, images, risk, grip, axis):
    """Compare the two directions with a common reference. Reverse both sides together."""
    size = images[0].width
    risk = np.asarray(risk)
    xy, unit, _ = look.geometry(fused, size)

    def side(p, other, order):
        base = look.evidence(p[order], other[order], images[order], risk[order])[order]
        pos, direction, _ = look.geometry(p, size)
        return np.column_stack((base, (pos - xy) * 100, (direction - unit) * 5, unit))

    scores = np.stack((side(f, b, slice(None)), side(b, f, slice(None, None, -1))), axis=1)
    current = ctx.describe(fused, images, grip, axis)
    # Keep the direction of the midpoint bias and the magnitude of the
    # disagreement. Neither changes when playback swaps the two candidates.
    midpoint = (f[:, :2] + b[:, :2]) / 2
    offsets = (midpoint - fused[:, :2]) / (size * 0.012)
    spread = np.abs(f[:, :2] - b[:, :2]) / (size * 0.02)
    features = np.column_stack((current, offsets, spread, scores[:, :, :-6].mean(1) * 0.25))
    points = np.stack((f[:, :2], b[:, :2]), axis=1)
    return scores, features, points / size, fused[:, :2] / size


def motion(features):
    # Avoid matching individual body and hand crops. Retain the estimated
    # geometry, reference marks, outline coverage and symmetric motion cues.
    return np.column_stack((features[:, :11] * 0.55, features[:, ctx.BOUNDARIES[-1] :]))


def train(inputs, target, steps=160):
    scores, features, points, base = inputs
    torch.manual_seed(42)
    net = Trust(scores.shape[-1], 1)
    x = torch.tensor(scores, dtype=torch.float32)
    delta = torch.tensor(576 * (points - target[:, None, :]), dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.03)
    for _ in range(steps):
        w = net(x).softmax(1)
        loss = (delta * w).sum(1).norm(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(
        gate=net.state_dict(),
        width=scores.shape[-1],
        static=ridge.train(features[:, : ctx.BOUNDARIES[-1]], target - base),
        grip_residual=ridge.train(features, target - base),
        geometry=ridge.train(motion(features), target - base),
    )


@torch.inference_mode()
def positions(models, inputs):
    scores, features, points, base = inputs
    gate = Trust(models["width"], 1)
    gate.load_state_dict(models["gate"])
    w = gate(torch.tensor(scores, dtype=torch.float32)).double().softmax(1).numpy()
    return dict(
        lookahead=base,
        forward=points[:, 0],
        gate=(points * w).sum(1),
        static=base + ridge.predict(models["static"], features[:, : ctx.BOUNDARIES[-1]]),
        grip_residual=base + ridge.predict(models["grip_residual"], features),
        geometry=base + ridge.predict(models["geometry"], motion(features)),
    )


def replace_grip(poses, xy):
    result = poses.copy()
    result[:, :2] = xy
    return result


def refine(model, f, b, fused, images, risk, grip, axis):
    _, features, _, base = describe(f, b, fused, images, risk, grip, axis)
    return replace_grip(fused, images[0].width * (base + ridge.predict(model, features)))


def load(hashes):
    record = read(OUTPUT / "training.json")
    hashes[str(MODEL)] = digest(MODEL)
    if record.pop("model") != hashes[str(MODEL)] or record["fusion"] != digest(look.MODEL):
        raise ValueError("Changed position or fusion checkpoint")
    state = torch.load(MODEL, map_location="cpu", weights_only=True)
    if state["meta"] != record:
        raise ValueError("Inconsistent position model")
    return state["models"]
