"""Estimate how much each of five palm fits can be trusted from image and clip evidence."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CONFIG = Path("configs/blender-palm-consensus.json")
OUTPUT = Path("runs/blender-palm-consensus")
ROUTING_CONFIG = Path("configs/blender-palm-routing.json")
ROUTING_OUTPUT = Path("runs/blender-palm-routing")
EXPERTS = ("track", "global", "global_control", "refined", "refined_control")
RULES = ("fallback_global", "equal", "rank", "soft", "joint", "split")
LOSSES = ("quality", "joint", "split")


def support(image, xy):
    """Fraction of visible body at three distances, including transparent padding outside the canvas."""
    phase = np.arange(32) * 2 * np.pi / 32
    rays = np.column_stack((np.cos(phase), np.sin(phase)))
    offsets = np.array([0.011, 0.022, 0.045])[:, None, None] * image.width * rays
    indices = np.floor(xy[:, None, None] + offsets).astype(int)
    valid = ((indices >= 0) & (indices < image.width)).all(-1)
    x, y = np.clip(indices, 0, image.width - 1).transpose(3, 0, 1, 2)
    return (np.asarray(image.getchannel("A"))[y, x] * valid).mean(-1) / 255


def motion(values, clips):
    """Compare local changes to the other hypotheses at the same time. Never span a cut."""
    out = np.zeros(values.shape[:2])
    for sl in clips:
        v = values[sl]
        if len(v) < 3:
            continue
        accel = np.linalg.norm(np.diff(v, n=2, axis=0), axis=-1)
        relative = np.log1p(accel) - np.log1p(np.median(accel, axis=1, keepdims=True))
        out[sl] = np.pad(relative, ((1, 1), (0, 0)), mode="edge")
    return out


def evidence(poses, images, axis, clips):
    p = np.stack([poses[k] for k in EXPERTS], axis=1).astype(float)
    if len(images) != len(p) or not np.isfinite(p).all():
        raise ValueError("Invalid palm candidates")
    size = images[0].width
    xy = p[:, :, :2]
    length = np.linalg.norm(p[:, :, 2:4], axis=2, keepdims=True)
    if np.min(length) < 1e-6 or np.linalg.norm(axis) < 0.5:
        raise ValueError("Degenerate direction")
    unit = p[:, :, 2:4] / length
    shape = length / np.linalg.norm(axis)
    context = np.stack([support(im, g) for im, g in zip(images, xy, strict=True)])
    # Share parameters between the otherwise matched arm and control networks.
    family = np.eye(3)[[0, 1, 1, 2, 2]]
    parts = [np.broadcast_to(family, p.shape[:2] + (3,)), context, shape, np.abs(p[:, :, 5:6]) / 10]
    for v in (xy / (size * 0.01), unit / 0.15, shape / 0.12):
        pair = np.linalg.norm(v[:, :, None] - v[:, None], axis=-1)
        parts.extend(
            [
                np.log1p(pair[:, :, 0:1]),
                np.log1p(pair[:, :, 1:3].mean(2, keepdims=True)),
                np.log1p(pair[:, :, 3:].mean(2, keepdims=True)),
                motion(v, clips)[:, :, None],
            ]
        )
    return p, torch.tensor(np.concatenate(parts, axis=2), dtype=torch.float32)


class Trust(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, heads, bias=False))

    def forward(self, features):
        return self.net(features)


def train(x, poses, targets, scores, loss):
    """Small shared network. One row per body frame, both layer IoUs averaged."""
    torch.manual_seed(42)
    model = Trust(x.shape[-1], 2 if loss == "split" else 1)
    trainer = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.03)
    # Coordinates are fractions of the canvas. Compare a short lever on the predicted axis
    # to avoid letting either the projected length or design size dominate the loss.
    p = torch.tensor(poses, dtype=x.dtype)
    t = torch.tensor(targets, dtype=x.dtype)
    direction = F.normalize(p[:, :, 2:4], dim=-1)
    truth = F.normalize(t[:, 2:4], dim=-1)
    quality = (torch.tensor(scores, dtype=x.dtype) * 12).softmax(1)
    for _ in range(160):
        logits = model(x)
        w = logits.softmax(1)
        ranking = -(quality[:, :, None] * logits.log_softmax(1)).sum(1).mean()
        if loss == "quality":
            objective = ranking
        else:
            delta = (w[:, :, :1] * p[:, :, :2]).sum(1) - t[:, :2]
            unit = F.normalize((w[:, :, -1:] * direction).sum(1), dim=-1)
            offset = delta + 0.12 * (unit - truth)
            # Include translation across the thin axis, which penalizes sideways slips.
            side = (delta[:, 0] * truth[:, 1] - delta[:, 1] * truth[:, 0]).abs()
            objective = 50 * (delta.norm(dim=1) + offset.norm(dim=1) + side).mean() + 0.3 * ranking
        trainer.zero_grad(set_to_none=True)
        (objective + 0.008 * logits.square().mean()).backward()
        trainer.step()
    return model.eval()


def blend(p, weights):
    """Keep projected length separate from angle, and never shrink a flipped width to zero."""
    position = weights[:, :, 0]
    orientation = weights[:, :, -1]

    def average(values, w):
        return np.einsum("nk,nkd->nd", w, values)

    length = np.linalg.norm(p[:, :, 2:4], axis=2, keepdims=True)
    unit = p[:, :, 2:4] / length
    vector = average(unit, orientation)
    norm = np.linalg.norm(vector, axis=1, keepdims=True)
    best = orientation.argmax(1)
    fallback = unit[np.arange(len(p)), best]
    heading = np.where(norm < 1e-6, fallback, vector / np.maximum(norm, 1e-6))
    width = p[:, :, 5:]
    sign = np.sign(average(np.sign(width), orientation))
    sign = np.where(sign == 0, np.sign(width[np.arange(len(p)), best]), sign)
    return np.concatenate(
        [
            average(p[:, :, :2], position),
            heading * average(length, orientation),
            average(p[:, :, 4:5], orientation),
            sign * average(abs(width), orientation),
        ],
        1,
    )


@torch.inference_mode()
def predict(p, features, models):
    weights = {k: m(features).softmax(1).double().numpy() for k, m in models.items()}
    for w in weights.values():
        w /= w.sum(1, keepdims=True)
    quality = weights["quality"]
    return dict(
        equal=blend(p, np.full_like(quality, 1 / len(EXPERTS))),
        rank=p[np.arange(len(p)), quality[:, :, 0].argmax(1)],
        soft=blend(p, quality),
        joint=blend(p, weights["joint"]),
        split=blend(p, weights["split"]),
    )


def restore(policy):
    import json

    if policy["config"] != json.loads(CONFIG.read_text()) or policy["selected"] not in RULES:
        raise ValueError("Unexpected consensus policy")
    models = {}
    for name in LOSSES:
        state = {k: torch.tensor(v, dtype=torch.float32) for k, v in policy["state"][name].items()}
        model = Trust(state["net.0.weight"].shape[1], 2 if name == "split" else 1)
        model.load_state_dict(state)
        models[name] = model.eval()
    return models


def review_inputs(x):
    """Keep the original estimate, then pool the two members of each other family symmetrically."""
    values = x.numpy().astype(float)
    return np.concatenate([values[:, 0], values[:, 1:3].mean(1), values[:, 3:].mean(1)], axis=1)


def calibrate(x, overlaps):
    """Ridge regression on the worse of the two scored layers. Scores are not probabilities."""
    values = review_inputs(x)
    mean = values.mean(0)
    scale = values.std(0).clip(min=0.05)
    z = (values - mean) / scale
    target = -np.log(0.02 + np.asarray(overlaps))
    coef = np.linalg.solve(z.T @ z + 60 * np.eye(z.shape[1]), z.T @ (target - target.mean()))
    return dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        coef=coef.tolist(),
        intercept=float(target.mean()),
        threshold=float(np.quantile(z @ coef + target.mean(), 0.80)),
    )


def review_scores(x, model):
    values = (review_inputs(x) - model["mean"]) / model["scale"]
    return values @ model["coef"] + model["intercept"]


def load_policy():
    from measure_palm_anatomy import digest
    from train_joint_grip import read

    path = OUTPUT / "selection.json"
    reviewer = read(OUTPUT / "reviewer.json")
    if reviewer["selection_sha256"] != digest(path):
        raise ValueError("Changed consensus selection")
    policy = read(path)
    return policy, reviewer, restore(policy)


@torch.inference_mode()
def consensus_fit(reference, frames, grip, axis, observations, hashes, *, method):
    from arm_fit import proposals
    from measure_palm_anatomy import digest
    from train_joint_grip import image

    policy, reviewer, models = load_policy()
    clips = [slice(None)]
    poses, _, _ = proposals(
        reference, frames, grip, axis, clips, policy["ratio"], hashes, observations=observations
    )
    if hashes != policy["hashes"]:
        raise ValueError("Changed consensus checkpoints")
    hashes[str(OUTPUT / "selection.json")] = reviewer["selection_sha256"]
    hashes[str(OUTPUT / "reviewer.json")] = digest(OUTPUT / "reviewer.json")
    images = [image(path) for path in frames]
    p, x = evidence(poses, images, axis, clips)
    if method == "consensus":
        method = policy["selected"]
    risk = review_scores(x, reviewer)
    applied = np.zeros(len(frames), dtype=bool)
    with_history = method in ("history", "paired")
    motion_method = "cap" if with_history or method in ("lookahead", "grip_residual", "geometry") else method
    if motion_method in (
        "routed",
        "residual",
        "context",
        "shared",
        "bidirectional",
        "bounded",
        "coast",
        "cap",
    ):
        blended = predict(p, x, models)["joint"]
        if method != "routed":
            import palm_residual

            if motion_method in ("context", "shared", "bidirectional", "bounded", "coast", "cap"):
                import palm_context

                model = palm_context.load(hashes)
                if method == "shared":
                    model = dict(examples=model["examples"], heads=model["shared"])
                changes = palm_context.predict(model, palm_context.describe(blended, images, grip, axis))
            else:
                model = palm_residual.load(hashes)
                changes = palm_residual.corrections(model, blended, images, grip, axis)
            blended = palm_residual.correct(blended, changes, images[0].width)
        if method in ("lookahead", "grip_residual", "geometry"):
            import palm_lookahead as look
            from train_wristpair import load_models

            f, b, features, applied = look.candidates(blended, images, risk, grip, axis, load_models(hashes))
            result, _ = look.predict(look.load(hashes), f, b, features)
            if method in ("grip_residual", "geometry"):
                import palm_gripgate

                models = palm_gripgate.load(hashes)
                if method == "grip_residual":
                    result = palm_gripgate.refine(models[method], f, b, result, images, risk, grip, axis)
                else:
                    _, features, _, base = palm_gripgate.describe(f, b, result, images, risk, grip, axis)
                    offsets = palm_residual.predict(models[method], palm_gripgate.motion(features))
                    result = palm_gripgate.replace_grip(result, images[0].width * (base + offsets))
            return result.tolist(), risk, reviewer, method, applied
        if motion_method in ("bidirectional", "bounded", "coast", "cap"):
            from bidirectional_palm import repair

            repaired = repair(blended, images, clips)
            if motion_method in ("bounded", "coast", "cap"):
                from measure_bounded import bounded
                from palm_pace import adapt

                proposed = adapt(blended, images, clips)
                repaired = bounded(blended, repaired, proposed, clips)
            if motion_method in ("coast", "cap"):
                from palm_coast import coast

                repaired = coast(blended, repaired, images, risk, clips, cap=motion_method == "cap")
            applied = np.any(repaired != blended, axis=1)
            if with_history:
                import palm_history

                if method == "paired":
                    from train_wristpair import load_models

                    models = load_models(hashes)
                else:
                    models = palm_history.load(hashes)
                features = palm_history.describe(repaired, images, grip, axis)
                delta = palm_history.predict(models, method, features)
                repaired = palm_residual.correct(repaired, delta, images[0].width)
            chosen = repaired.tolist()
        else:
            base = poses["fallback_global"]
            arc = continue_arc(base, p, images[0].width, clips)
            applied = np.any(arc != base, axis=1)
            chosen = route_poses(base, arc, blended).tolist()
    else:
        chosen = poses[method] if method in poses else predict(p, x, models)[method].tolist()
    return chosen, risk, reviewer, method, applied


def continue_arc(poses, candidates, size, clips):
    """Continue a reliably observed curve for up to two uncertain frames.

    A constant-speed rotation under orthographic projection has sinusoidal screen
    coordinates. Successive displacement vectors satisfy d[t+1] = 2 cos(w) d[t] - d[t-1].
    Check that the predictions still move along that curve before using it.
    """
    base = np.array(poses, dtype=float)
    corrected = base.copy()
    spread = np.linalg.norm(candidates[:, :, :2] - base[:, None, :2], axis=2).max(1) / size
    for sl in clips:
        indices = np.arange(len(base))[sl]
        stop = 0
        for t in range(4, len(indices)):
            if t < stop:
                continue
            head = indices[t - 4 : t]
            tail = indices[t : t + 2]
            if spread[head].max() > 0.014 or spread[tail[0]] < 0.014:
                continue
            v = np.diff(base[head, :2], axis=0) / size
            a, b = np.diff(v, axis=0)
            if np.min(np.linalg.norm(v, axis=1)) < 0.009 or min(np.linalg.norm(a), np.linalg.norm(b)) < 0.015:
                continue
            if a @ b < 0.75 * np.linalg.norm(a) * np.linalg.norm(b):
                continue
            # Regularize an ill-conditioned estimate around a moderate turn per frame.
            k = ((v[0] + v[2]) @ v[1] + 1.7 * 0.06**2) / (v[1] @ v[1] + 0.06**2)
            if not 1.4 <= k <= 1.95:
                continue
            u, w = v[-2:]
            origin = base[head[-1], :2] / size
            angles = np.unwrap(np.arctan2(base[head, 3], base[head, 2]))
            step = np.diff(angles).mean()
            for j, i in enumerate(tail, 1):
                u, w = w, k * w - u
                origin = origin + w
                observed = (base[i, :2] - base[i - 1, :2]) / size
                error = origin - base[i, :2] / size
                speed = np.linalg.norm(w)
                if (
                    speed < 0.02
                    or not 0.3 * speed <= np.linalg.norm(observed) <= 2 * speed
                    or observed @ w < 0.45 * np.linalg.norm(observed) * speed
                    or np.linalg.norm(error) > 0.065
                ):
                    break
                corrected[i, :2] += size * 0.8 * error
                angle = np.arctan2(base[i, 3], base[i, 2])
                change = (angles[-1] + j * step - angle + np.pi) % (2 * np.pi) - np.pi
                if abs(change) < 0.65 and np.max(np.abs(np.diff(angles))) < 0.6:
                    theta = angle + 0.8 * change
                    corrected[i, 2:4] = np.linalg.norm(base[i, 2:4]) * np.array(
                        [np.cos(theta), np.sin(theta)]
                    )
                stop = t + j
    return corrected


def route_poses(base, arc, joint):
    """Use a forecast exactly where the curve rule changed the fallback, otherwise the learned blend."""
    return np.where(np.any(np.asarray(base) != arc, axis=1, keepdims=True), arc, joint)
