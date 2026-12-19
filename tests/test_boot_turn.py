from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def turn(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import turn_boot

    return turn_boot


def test_surface_translation_and_disocclusion(turn):
    points = np.array([[41, 71], [47, 71], [47, 76], [41, 76]], float)
    mesh = (None, np.array([[0, 1, 2], [0, 2, 3]]))
    pixels = np.zeros((96, 96, 4))
    pixels[72:75, 43:46] = [0.25, 0, 0, 0.5]
    mask = np.zeros((96, 96))
    mask[70, 45] = 1
    for x, y in ((0, 0), (3, -2)):
        moved = turn.transport(pixels, mesh, points, points + [x, y], mask, 0)
        np.testing.assert_allclose(moved, np.roll(pixels, (y, x), axis=(0, 1)), atol=1e-12)
    extended = turn.transport(pixels, mesh, points, points, mask, 0.25)
    np.testing.assert_allclose(extended[70, 45], [0.125, 0, 0, 0.25])


def test_blend_ignores_hidden_color(turn):
    old = np.array([[[255, 0, 0, 0], [255, 0, 0, 255]]], np.uint8)
    new = np.array([[[0, 0, 255, 255], [0, 0, 255, 255]]], np.uint8)
    np.testing.assert_array_equal(turn.blend(old, new), [[[0, 0, 255, 153], [102, 0, 153, 255]]])


def test_yaw_rotates_both_legs_around_hip_midpoint(turn):
    from leg_track import camera

    leg = np.array([[0.1, 0, 0.9], [0.13, 0, 0.5], [0.17, 0, 0.1], [0.14, -0.12, 0.06]])
    joints = np.stack([leg, leg * [-1, 1, 1]])
    template = dict(joints=joints, xyz=leg, weights=np.eye(3)[[0, 1, 2, 2]], faces=[[0, 1, 2]])
    projection = 47 * camera(0.3, 0.1)
    q = np.zeros((18, 2))
    q[8:16] = joints.transpose(1, 0, 2).reshape(-1, 3) @ projection.T + [48, 88]
    neutral, rotated = turn.rotations(template, q, [0, 30])
    np.testing.assert_allclose(neutral, projection, atol=1e-6)
    np.testing.assert_allclose(rotated, 47 * camera(0.3 - np.pi / 6, 0.1), atol=1e-6)
    for p in (neutral, rotated):
        legs = turn.oriented_legs(template, None, q, p)
        for i, model in enumerate(legs):
            xy, pose = model.project(np.zeros((1, 4)))
            expected = (joints[i] - joints[:, 0].mean(0)) @ p.T + q[8:10].mean(0)
            np.testing.assert_allclose(pose[0], expected, atol=1e-6)
            np.testing.assert_allclose(xy, pose, atol=1e-6)


def test_facing_recovers_signed_yaw_and_ignores_small_changes(turn, monkeypatch):
    import turn_pose

    monkeypatch.setattr(turn_pose, "rotations", lambda t, q, yaw: np.zeros((len(yaw), 2, 3)))
    q = np.zeros((18, 2))
    q[8:10, 1] = 48
    masks = np.zeros((25, 96, 96))
    masks[9, 10:35, 40:55] = 1
    masks[13, 10:35, 40:49] = 1

    def track(i):
        target = np.roll(masks[[i] * 3], (2, -3), axis=(1, 2))
        return turn_pose.facing(
            {"joints": np.zeros((2, 4, 3))},
            {"xyz": np.zeros((3, 3)), "faces": [[0, 1, 2]]},
            lambda *args: masks,
            q,
            target,
        )[0]

    np.testing.assert_array_equal(track(9), [-12] * 3)
    np.testing.assert_array_equal(track(13), [0] * 3)


def test_invalid_inputs_rejected_before_solving(turn):
    empty = np.zeros((96, 96))
    q = np.zeros((18, 2))
    with pytest.raises(ValueError, match="body"):
        turn.predict(None, None, None, q, empty, empty[None], {})
    with pytest.raises(ValueError, match="boot"):
        turn.predict(None, None, None, q, empty + 1, empty[None] + 1, {"empty": np.zeros((96, 96, 4))})
    with pytest.raises(ValueError, match="hip"):
        turn.predict(None, None, None, q, empty + 1, empty[None] + 1, {})


def test_pair_overlap_can_hide_swapped_foot_identity(turn):
    from score_boot_turn import foot_errors

    truth = np.zeros((2, 18, 2))
    truth[:, [13, 15], 0] = 8
    points = truth.copy()
    points[1, 12:16] = points[1, [13, 12, 15, 14]]
    assert foot_errors(points, truth) == dict(labeled=4.0, unordered=0.0, prefer_swap=[1])


def test_frozen_mask_is_penalized_for_missing_motion(turn):
    from score_boot_turn import motion

    truth = np.zeros((3, 6, 6), np.uint8)
    truth[np.arange(3), 2, [1, 2, 4]] = 255
    for errors in motion(truth, truth).values():
        assert not errors.any()
    frozen = motion(truth[[0, 0, 0]], truth)
    np.testing.assert_array_equal(frozen["velocity"], [1, 2])
    np.testing.assert_array_equal(frozen["acceleration"], [1])
    np.testing.assert_array_equal(frozen["alpha_change"], [2, 2])
    with pytest.raises(ValueError, match="empty"):
        motion(truth * 0, truth)


def test_identity_check_requires_motion_and_previous_fit_to_agree(turn):
    from score_foot_identity import assignments

    truth = np.zeros((5, 18, 2))
    truth[:, 12:16, 0] = np.arange(5)[:, None] + [4, 20, 7, 23]
    points = truth.copy()
    points[2, 12:16] = points[2, [13, 12, 15, 14]]
    fits = assignments(points, truth)
    np.testing.assert_array_equal(fits["smooth"], truth)
    np.testing.assert_array_equal(fits["agreed"], truth)
    np.testing.assert_array_equal(assignments(points, points)["agreed"], points)
    np.testing.assert_array_equal(assignments(truth, points)["agreed"], truth)
