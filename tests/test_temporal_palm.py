from pathlib import Path

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def temporal(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import temporal_palm

    return temporal_palm


def test_dynamic_path_repairs_consecutive_disagreements_at_clip_end(temporal):
    path = np.stack((np.arange(6) * 14.0, np.arange(6) * 8.0), axis=1)
    wrong = path.copy()
    wrong[-2:] += [90.0, -46.0]
    values = np.stack([wrong, path])
    bases = np.broadcast_to(np.eye(3), (2, 6, 3, 3))
    for candidates in (values, values[::-1]):
        p, r = temporal.track(candidates, bases, 576)
        np.testing.assert_allclose(p, path)
        np.testing.assert_allclose(r, bases[0])
    # A two-frame clip cannot identify an acceleration outlier.
    p, _ = temporal.track(values[:, -2:], bases[:, -2:], 576)
    np.testing.assert_allclose(p, values.mean(0)[-2:])


def test_constant_turn_across_angle_wrap_and_camera_plane(temporal):
    for axis in ("y", "z"):
        poses = temporal.Rotation.from_euler(axis, np.arange(70, 240, 15)[:, None], degrees=True).as_matrix()
        np.testing.assert_allclose(temporal.smooth(poses, 3.0, True), poses, atol=1e-10)


def test_filter_matches_dense_small_angle_solution(temporal):
    theta = np.array([0.01, 0.07, -0.04, 0.05, -0.02, 0.08])
    d = np.diff(np.eye(len(theta)), n=2, axis=0)
    expected = np.linalg.solve(np.eye(len(theta)) + 0.6 * d.T @ d, theta)
    noisy = temporal.Rotation.from_euler("z", theta[:, None]).as_matrix()
    current = temporal.smooth(noisy, 0.6, False)
    np.testing.assert_allclose(
        current, temporal.Rotation.from_euler("z", expected[:, None]).as_matrix(), atol=1e-10
    )


def test_adaptive_filter_preserves_a_sharp_turn(temporal):
    poses = temporal.Rotation.from_euler("x", np.array([0, 0, 0, 1.4, 1.4, 1.4])[:, None]).as_matrix()
    smooth = temporal.smooth(poses, 0.6, False)
    robust = temporal.smooth(poses, 0.6, True)
    assert np.abs(robust - poses).max() < 0.01 < np.abs(smooth - poses).max()


def test_reference_rotation_does_not_change_width_or_length(temporal):
    from refine_palm import projected_shape

    axes = temporal.Rotation.from_rotvec([[1.0, 0.2, 0.3], [0.2, -0.8, 1.0]]).as_matrix()
    target = np.array([[0.0, -1.0], [1.0, 0.0]])
    fitted = temporal.aligned(axes, target)
    for x, y, unit in zip(axes, fitted, target, strict=True):
        np.testing.assert_allclose(y[0, :2] / np.linalg.norm(y[0, :2]), unit, atol=1e-10)
        np.testing.assert_allclose(projected_shape(x, 100, 10, 2), projected_shape(y, 100, 10, 2))
    np.testing.assert_allclose(np.linalg.det(fitted), 1.0)


def test_flat_control_conserves_alpha_and_matches_training(temporal):
    pixels = np.random.default_rng(42).integers(256, size=(16, 16, 4), dtype=np.uint8)
    gray = temporal.flat(Image.fromarray(pixels))
    np.testing.assert_array_equal(np.asarray(gray)[:, :, 3], pixels[:, :, 3])
    np.testing.assert_array_equal(
        temporal.joint.image_channels(gray)[0], pixels[:, :, 3].astype(int) * 153 // 255
    )


def test_assisted_clip_preserves_shape_and_handles_wrap(temporal):
    poses = [[10.0, 20.0, 3.0, 4.0, 0.1, -0.8]] * 3
    a = temporal.key_directions(poses, [170, -170])
    np.testing.assert_allclose(a[1], [10.0, 20.0, -5.0, 0.0, 0.1, -0.8], atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(np.array(a)[:, 2:4], axis=1), 5.0)
    pinned = temporal.fixed_position(a, [2.0, 3.0])
    np.testing.assert_allclose(np.array(pinned)[:, 2:], np.array(a)[:, 2:])
    assert a[0][:2] == [10.0, 20.0]
    with pytest.raises(ValueError):
        temporal.key_directions(poses[:1], [20.0, 30.0])
    with pytest.raises(ValueError):
        temporal.fixed_position(poses, [np.nan, 1.0])


def test_hold_has_no_evidence_for_a_turn(temporal):
    points = np.tile([[[1.0, 2.0]], [[4.0, 6.0]]], (1, 7, 1))
    axes = np.broadcast_to(np.eye(3), (2, 7, 3, 3))
    methods = temporal.options(points, axes, axes[:, 0], [70.0, 0.0], 576)
    for result in methods.values():
        np.testing.assert_allclose(result, np.tile([2.5, 4.0, 70.0, 0.0, 0.0, 10.0], (7, 1)), atol=1e-9)


def test_wrap_around_frame_turn_error(temporal):
    from report_temporal_palm import rotation_errors

    def vectors(deg):
        rad = np.deg2rad(deg)
        return np.stack((np.cos(rad), np.sin(rad)), axis=1)

    np.testing.assert_allclose(rotation_errors(vectors([178, -175]), vectors([170, 179])), [2.0])
