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


def test_history_uses_previous_images_and_no_future_frames(ctx):
    import palm_history as hist

    frames = []
    poses = []
    for x in (10, 15, 20, 25, 30):
        im = Image.new("RGBA", (64, 64))
        im.paste((50, 50, 50, 255), (x, 14, x + 12, 32))
        frames.append(im)
        poses.append([x, 20, 3, 4, 0, 10])

    def describe(n):
        return hist.describe(poses[:n], frames[:n], [16, 20], [3, 4])

    full = describe(5)
    np.testing.assert_array_equal(full[:3], describe(3))
    np.testing.assert_array_equal(
        full[:, : ctx.BOUNDARIES[-1]], ctx.describe(poses, frames, [16, 20], [3, 4])
    )
    assert full.shape == (5, hist.BOUNDARIES[-1])
    assert not full[0, ctx.BOUNDARIES[-1] :].any()
    assert full[1, hist.BOUNDARIES[-2] :].max() > 0
    assert full[1, hist.BOUNDARIES[-2] :].min() < 0
    np.testing.assert_allclose(
        full[-1, ctx.BOUNDARIES[-1] : hist.BOUNDARIES[-2]].reshape(3, 4)[:, 0], 5 / (0.09 * 64)
    )


def test_history_preserves_scale_and_ignores_body_color(ctx):
    import palm_history as hist

    a = Image.new("RGBA", (48, 48), (50, 50, 50, 255))
    b = Image.new("RGBA", (48, 48), (255, 0, 0, 255))
    poses = np.array([[20, 22, 3, 4, 0, 10], [21, 23, 4, 3, 0, 11]], dtype=float)
    x = hist.describe(poses, [a, a], [20, 20], [3, 4])
    poses[:, 2:4] *= 3
    y = hist.describe(poses, [a, b], [20, 20], [9, 12])
    np.testing.assert_allclose(x, y)
    assert not x[:, hist.BOUNDARIES[-2] :].any()


def test_extra_feature_blocks_fit_independent_scales(ctx):
    import palm_history as hist

    rng = np.random.default_rng(42)
    x = rng.normal(0, 0.01, (12, hist.BOUNDARIES[-1]))
    y = rng.normal(0, 0.01, (12, 4))
    params = ctx.optimize(x, y, np.repeat([0, 1], 6), steps=3, boundaries=hist.BOUNDARIES)
    assert params.shape == (3, len(hist.FIELDS) + 2)
    model = ctx.fit(x, y, params, boundaries=hist.BOUNDARIES)
    assert np.isfinite(ctx.predict(model, x)).all()


def test_direction_guard_distinguishes_turn_from_single_bad_step(ctx):
    from measure_bend import checks

    images = []
    for x in (10, 20, 30, 34, 37, 40):
        im = Image.new("RGBA", (100, 100))
        im.paste((0, 0, 0, 255), (x, 20, x + 25, 40))
        images.append(im)
    base = np.array([[10, 24], [20, 20], [30, 20], [34, 22], [37, 25], [40, 28]], dtype=float)
    cap = base.copy()
    cap[-1] = [40, 20]
    risk = [0.6, 0.6, 0.6, 1.0, 1.5, 2.0]
    first, consistent, arc = checks(base, cap, images, risk)
    np.testing.assert_array_equal(first, base)
    np.testing.assert_array_equal(consistent, base)
    assert 20 < arc[-1, 1] < 28
    risk[3] = 2.0
    first, consistent, arc = checks(base, cap, images, risk)
    np.testing.assert_array_equal(first, base)
    np.testing.assert_array_equal(consistent, cap)
    np.testing.assert_array_equal(arc, cap)


def test_wrist_comparison_holds_timing_and_other_joints_fixed(ctx):
    import copy
    import train_wristpair as pair

    config = pair.read(pair.CONFIG)
    for motion in ("high", "wide", "cross"):
        pair.verify_motion(config, config, motion + "a", motion + "b")
    for field, index in (("timing", 2), ("controls", 1), ("controls", 3)):
        changed = copy.deepcopy(config)
        changed[field]["highb"][index] += 1
        with pytest.raises(ValueError):
            pair.verify_motion(config, changed, "higha", "highb")
    with pytest.raises(ValueError):
        pair.verify_pair([0, 0, 0, 2], [0, 0, 0, 2])


def test_wrist_contrast_is_signed_across_wraparound(ctx):
    from report_bend import contrast

    x, y = np.cos(np.deg2rad(179)), np.sin(np.deg2rad(179))
    assert contrast([x, y], [x, -y]) == pytest.approx(2)
    assert contrast([x, -y], [x, y]) == pytest.approx(-2)


def test_overlapping_masks_can_hide_grip_regressions(ctx):
    from report_bend import frame_deltas

    rows = [
        dict(folder=f"first/{design}", a=dict(visible=0.4, grip_px=2), b=dict(visible=iou, grip_px=5))
        for design, iou in (("left", 0.3), ("right", 0.7))
    ]
    diff = frame_deltas(rows, "a", "b")
    assert diff["frames"] == diff["grip_worse"] == diff["overlap_up_grip_worse_by_2px"] == 1
    with pytest.raises(ValueError):
        frame_deltas(rows[:1], "a", "b")
