from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch


@pytest.fixture
def ctx(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import palm_context

    return palm_context


def test_context_preserves_original_features_and_ignores_art_length(ctx):
    image = Image.new("RGBA", (80, 80), (255, 0, 0, 255))
    pose = [4, 6, 3, 4, 1, -8]
    x = ctx.features(pose, [40, 50], [2, 1], image)
    original = ctx.prior.features(pose, [40, 50], [2, 1], image)
    np.testing.assert_array_equal(x[:731], original)
    y = ctx.features([4, 6, 6, 8, 1, -8], [40, 50], [4, 2], image)
    np.testing.assert_allclose(x, y)
    assert len(x) == ctx.BOUNDARIES[-1]
    assert 0 < x[731:1055].mean() < 1 / 3
    outside = ctx.features([-20, 6, 3, 4, 1, -8], [40, 50], [2, 1], image)
    assert not outside[731:].any()


def test_crop_follows_screen_angle(ctx):
    alpha = Image.new("L", (20, 20))
    alpha.paste(255, (10, 0, 20, 20))
    horizontal = ctx.crop(alpha, (10, 10), 12, 12, np.array([1.0, 0.0])).reshape(12, 12)
    vertical = ctx.crop(alpha, (10, 10), 12, 12, np.array([0.0, 1.0])).reshape(12, 12)
    np.testing.assert_array_equal(vertical, np.rot90(horizontal))


def test_identical_scales_reproduce_the_prior_kernel(ctx):
    rng = np.random.default_rng(42)
    x = rng.normal(0, 0.02, (12, 1199))
    y = rng.normal(0, 0.01, (12, 4))
    prior = ctx.prior.train(x[:, :731], y)
    params = np.log([[1.0] * 10 + [ctx.prior.RIDGE, ctx.prior.GAIN]])
    params[:, 8:10] = -np.inf
    expected = ctx.prior.predict(prior, x[:, :731])
    for n in (1, 3):
        model = ctx.fit(x, y, np.repeat(params, n, axis=0))
        np.testing.assert_allclose(ctx.predict(model, x), expected, atol=1e-10)


def test_each_head_controls_only_its_component(ctx):
    x = torch.zeros((1, 1199), dtype=torch.float64)
    heads = [(torch.ones(1199), torch.full((1, 4), v, dtype=torch.float64)) for v in (1, 2, 3)]
    result = ctx.predict(dict(examples=x, heads=heads), x)
    np.testing.assert_array_equal(result, [[1, 1, 2, 3]])


def test_kernel_training_requires_distinct_cohorts(ctx):
    x = np.zeros((8, 1199))
    y = np.zeros((8, 4))
    with pytest.raises(ValueError):
        ctx.optimize(x, y, np.zeros(8), steps=2)
    result = ctx.optimize(x, y, np.repeat([0, 1], 4), steps=2)
    assert result.shape == (3, 12)
    assert np.isfinite(result).all()


def test_slow_steps_respect_cuts_and_retraced_silhouettes(ctx):
    from measure_pause import slow_steps

    def frame(x):
        image = Image.new("RGBA", (100, 100))
        image.paste((50, 50, 50, 255), (x, 20, x + 24, 50))
        return image

    poses = [[x, 40, 4, 3, 0, 10] for x in (10, 20, 30, 45)]
    for endpoint in (28, 32):
        images = [frame(x) for x in (10, 20, 30, endpoint)]
        actual = slow_steps(poses, images, [slice(None)])
        np.testing.assert_allclose(actual[-1, :2], [endpoint, 40])
        cut = slow_steps(poses, images, [slice(0, 2), slice(2, 4)])
        np.testing.assert_array_equal(cut, poses)
    normal = [frame(x) for x in (10, 20, 30, 40)]
    np.testing.assert_array_equal(slow_steps(poses, normal, [slice(None)]), poses)
