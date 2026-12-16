"""Train a time-symmetric fusion rule on previous paired clips and their return trips."""

from pathlib import Path
import numpy as np
import torch

from equipment_fitter.data import save_json
from measure_consensus import banks
from measure_palm_anatomy import digest, fresh
from measure_restart import estimator
from measure_temporal_palm import clip_inputs
from palm_consensus import Trust
import palm_lookahead as look
from train_joint_grip import read, image
import train_wristpair as pair


def trips(clips, keys, truth):
    """Use each approach alone and with either exit, with no interpolation of target labels."""
    by_name = {truth[keys[sl.start]]["clip"]: list(range(sl.start, sl.stop)) for sl in clips}
    for name, ids in by_name.items():
        yield ids
        for sign in "ab":
            yield ids + by_name[name[:-1] + sign][-2::-1]


@torch.inference_mode()
def samples():
    cfg = read(pair.CONFIG)
    source = fresh(cfg, pair.OUTPUT)
    rows = {r["folder"]: r for r, _ in source[-1]}
    hashes = {str(banks.BASELINE): digest(banks.BASELINE)}
    extra = {}
    estimate, _ = estimator(hashes, extra)
    models = pair.load_models(extra)
    blocks = []
    dest = pair.OUTPUT / "fresh-test"
    for ref, paths, grip, axis, clips, entries in clip_inputs(source, dest, "studio"):
        keys = [frame[0][0] for frame in entries]

        def flat(p):
            return dest / "flat" / p.relative_to(source[0])

        inputs, slices = [], []
        for ids in trips(clips, keys, rows):
            slices.append(slice(len(inputs), len(inputs) + len(ids)))
            inputs.extend(ids)
        batch = [flat(paths[i]) for i in inputs]
        images = [image(p) for p in batch]
        direct, risk = estimate(flat(ref), batch, grip, axis, images, slices)
        for sl in slices:
            f, b, x, _ = look.candidates(direct[sl], images[sl], risk[sl], grip, axis, models)
            guides = [rows[keys[i]]["parts"][0] for i in inputs[sl]]
            target = np.array([[*g["origin"][:2], *g["axes"][0][:2]] for g in guides])
            blocks.append((x, np.stack((f[:, :4], b[:, :4]), axis=1), target))
        print(ref, len(blocks), flush=True)
    return [np.concatenate(a) for a in zip(*blocks)], dict(
        inputs=hashes | extra,
        manifest=digest(source[0] / "frames.json"),
        clips=len(blocks),
        paired=digest(pair.MODEL),
        training=digest(Path(__file__)),
        fusion=digest(Path(look.__file__)),
    )


def fit(x, p, target, steps=220):
    torch.manual_seed(42)
    net = Trust(x.shape[-1], 3)
    opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.03)
    x, p, target = [torch.as_tensor(a, dtype=torch.float32) for a in (x, p, target)]

    def polar(v):
        return torch.atan2(v[..., 3], v[..., 2]), v[..., 2:4].norm(dim=-1).log()

    def wrap(a):
        return torch.atan2(a.sin(), a.cos())

    angle, length = polar(p)
    truth, scale = polar(target)
    arc = wrap(angle[:, 0] - angle[:, 1])
    for _ in range(steps):
        w = net(x).softmax(1)
        pos = (p[:, :, :2] * w[:, :, :1]).sum(1)
        turn = angle[:, 1] + w[:, 0, 1] * arc
        size = (length * w[:, :, 2]).sum(1)
        loss = (pos - target[:, :2]).norm(dim=1) + 35 * wrap(turn - truth).abs() + 25 * (size - scale).abs()
        opt.zero_grad()
        loss.mean().backward()
        opt.step()
    return net.eval()


if __name__ == "__main__":
    torch.set_num_threads(2)
    if look.MODEL.exists():
        raise ValueError("Fusion model already frozen")
    (x, p, y), meta = samples()
    net = fit(x, p, y)
    meta.update(width=x.shape[-1], frames=len(x))
    look.OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(meta=meta, state=net.state_dict()), look.MODEL)
    save_json(look.OUTPUT / "training.json", dict(**meta, model=digest(look.MODEL)))
    print(len(x), "training frames")
