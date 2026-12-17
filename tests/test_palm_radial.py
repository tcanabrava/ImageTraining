from pathlib import Path

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def radial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import palm_radial

    return palm_radial


def test_rings_keep_direction_and_pad_at_canvas_edge(radial):
    alpha = np.zeros((128, 128), dtype=np.uint8)
    alpha[:, 64:] = 255
    im = Image.new("RGBA", (128, 128))
    im.putalpha(Image.fromarray(alpha))
    center = np.array([64, 64])
    a = radial.rings(im, center, np.eye(2))
    b = radial.rings(im, center, -np.eye(2))
    np.testing.assert_allclose(a.mean(1), b.mean(1), atol=1e-12)
    np.testing.assert_allclose(a[:, 0], 1)
    np.testing.assert_allclose(b[:, 0], 0)
    np.testing.assert_allclose(a[:, 8], 0.5)
    np.testing.assert_allclose(a, np.roll(b, 16, axis=1), atol=1e-12)
    edge = radial.rings(im, np.array([128, 64]), np.eye(2))
    np.testing.assert_allclose(edge[:, 0], 0)
    np.testing.assert_allclose(edge[:, 16], 1)


def example():
    rng = np.random.default_rng(413)
    f = np.array([[x, 36.0, 5.0, 4.0, 0.05, 2.0] for x in (11, 16, 24, 29, 30)])
    b = f + rng.normal(0, 0.6, f.shape)
    images = [Image.fromarray(rng.integers(0, 256, (64, 64, 4), dtype=np.uint8)) for _ in f]
    return f, b, (f + b) / 2, images, rng.random(len(f)), np.array([20, 35]), np.array([5, 4])


def test_relative_features_rotate_with_hand_and_reference(radial):
    f, b, p, images, risk, grip, axis = example()
    x = radial.describe(f, b, p, images, risk, grip, axis)
    rot = np.array([[0, 1], [-1, 0]])
    offset = np.array([0, 64])

    def turn(q):
        return np.column_stack((q[:, :2] @ rot.T + offset, q[:, 2:4] @ rot.T, q[:, 4:]))

    y = radial.describe(
        turn(f),
        turn(b),
        turn(p),
        [im.transpose(Image.Transpose.ROTATE_90) for im in images],
        risk,
        rot @ grip + offset,
        rot @ axis,
    )
    for k in ("near", "wide", "relative"):
        np.testing.assert_allclose(x[k], y[k], atol=1e-12)
    xy = radial.project(f[:, :2], x["axes"])
    np.testing.assert_allclose(radial.project(xy, x["axes"].transpose(0, 2, 1)), f[:, :2])
    with pytest.raises(ValueError):
        radial.basis(np.zeros((1, 6)))


def test_radial_methods_reverse_together_and_preserve_controls(radial):
    f, b, p, images, risk, grip, axis = example()
    x = radial.describe(f, b, p, images, risk, grip, axis)
    rev = radial.describe(b[::-1], f[::-1], p[::-1], images[::-1], risk[::-1], grip, axis)
    for k in x:
        np.testing.assert_allclose(x[k], rev[k][::-1], atol=1e-12)
    target = (p[:, :2] + [1, 2]) / 64
    models = radial.train(x, target)
    fits = radial.predict(models, x)
    backwards = radial.predict(models, rev)
    assert tuple(fits) == radial.METHODS
    for m in radial.METHODS:
        np.testing.assert_allclose(fits[m], backwards[m][::-1], atol=1e-10)
    np.testing.assert_allclose(fits["lookahead"], p[:, :2] / 64)
    for a, b in (("geometry", "axis"), ("rays", "combined")):
        np.testing.assert_array_equal(models[a]["examples"], models[b]["examples"])
    support = radial.confidence(models["relative"]["examples"], x["relative"])
    assert np.all((0 < support) & (support < 1))
    np.testing.assert_allclose(
        fits["adaptive"] - x["base"], support[:, None] * (fits["relative"] - x["base"])
    )


def test_kernel_support_falls_to_zero_for_distant_inputs(radial):
    import torch

    train = torch.zeros((1, 2), dtype=torch.float64)
    near, far = radial.confidence(train, [[0, 0], [100, 100]])
    assert near == pytest.approx(1 / (1 + radial.ridge.RIDGE))
    assert far == 0


def test_radial_exits_share_timing_arm_and_wrist_prefix(radial):
    from train_joint_grip import read

    cfg = read(radial.CONFIG)
    start = cfg["branch"] + 1
    for m in cfg["motions"]:
        if m.endswith("reverse"):
            twin = m.removesuffix("reverse") + "continue"
            for field in ("motions", "timing", "controls"):
                assert cfg[field][m] == cfg[field][twin]
            a, b = cfg["wrist"][m], cfg["wrist"][twin]
            assert len(a) == len(b) == len(cfg["timing"][m]) == cfg["phases"]
            assert a[:start] == b[:start] and a[start - 1] == 0
            assert a[start - 2] * a[start] > 0
            np.testing.assert_array_equal(a[start:], -np.array(b[start:]))
