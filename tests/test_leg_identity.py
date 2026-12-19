import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def tracker(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import leg_identity

    return leg_identity


def trajectory():
    p = np.zeros((7, 18, 2))
    p[:, 8:10] = [[49, 40], [47, 40]]
    for i, t in enumerate(range(-3, 4)):
        p[i, 10:16, 0] = 48 + t * np.array([3, -3, 5, -5, 5, -5])
        p[i, 10:16, 1] = [60, 59, 80, 78, 82, 80]
    return p


def test_whole_leg_swap_preserves_hip_and_motion(tracker):
    truth = trajectory()
    points = truth.copy()
    points[1:3, 10:16] = truth[1:3, [11, 10, 13, 12, 15, 14]]
    original = points.copy()
    predicted, changed = tracker.link_legs(points)
    np.testing.assert_array_equal(changed, [False, True, True, False, False, False, False])
    np.testing.assert_array_equal(predicted, truth)
    np.testing.assert_array_equal(points, original)
    np.testing.assert_array_equal(tracker.link_legs(points[::-1])[0], truth[::-1])
    np.testing.assert_array_equal(tracker.link_legs(points * 2 + [5, 7])[0], truth * 2 + [5, 7])


def test_leg_assignment_minimizes_full_path_energy(tracker):
    points = np.random.default_rng(42).normal(size=(6, 18, 2))
    separation = ((points[:, 8] - points[:, 9]) ** 2).sum(1)

    def cost(path):
        legs = points[:, 10:16].reshape(6, 3, 2, 2).copy()
        mask = np.array(path, bool)
        legs[mask] = legs[mask, :, ::-1]
        return np.square(np.diff(legs, n=2, axis=0)).sum() + 4 * separation[mask].sum()

    expected = min(product((False, True), repeat=6), key=cost)
    np.testing.assert_array_equal(tracker.link_legs(points)[1], expected)


def test_no_acceleration_evidence_preserves_labels(tracker):
    for n in (1, 2):
        p = trajectory()[:n]
        np.testing.assert_array_equal(tracker.link_legs(p)[0], p)
    with pytest.raises(ValueError):
        tracker.link_legs(trajectory()[:0])
    with pytest.raises(ValueError):
        tracker.link_legs(trajectory() * np.nan)


def test_side_error_counts_a_miss_and_a_spill(tracker):
    from score_leg_identity import side_scores

    left = np.array([[0, 1, 1, 2]])
    changed = np.array([[0, 1, 2, 2]])
    assert side_scores(left, changed) == dict(iou=0.5, pair_iou=1.0, shared=3, wrong=1)
    assert side_scores(left, left)["iou"] == 1
    assert side_scores(np.zeros_like(left), left)["iou"] == 0


def test_side_output_uses_anatomical_labels_and_does_not_change_boot_alpha(tracker, tmp_path):
    from project_boot_turn import save_identity

    points = trajectory()[[0, -1]]
    pixels = np.zeros((96, 96, 4), np.uint8)
    pixels[80, [33, 63], 3] = 128
    pixels[79, 33, 3] = 127
    frames = [Image.fromarray(pixels)] * 2
    save_identity(tmp_path, points, frames)
    labels = json.loads((tmp_path / "legs.json").read_text())
    np.testing.assert_array_equal(labels["xy"], points[:, 10:16])
    assert labels["exchanged_frames"] == []
    for i, x in enumerate([33, 63]):
        mask = np.asarray(Image.open(tmp_path / "sides" / f"{i:04d}.png"))
        assert mask[80, x, 0] == mask[80, 96 - x, 2] == 255
        assert np.count_nonzero(mask[..., 3]) == 2
        np.testing.assert_array_equal(frames[i], pixels)


def test_endpoint_guard_requires_a_neighbor_unless_a_user_identifies_the_endpoint(tracker):
    truth = trajectory()
    points = truth.copy()
    points[0, 10:16] = truth[0, [11, 10, 13, 12, 15, 14]]
    assert tracker.anchor_frame(points) == 0
    np.testing.assert_array_equal(tracker.link_legs(points)[0], truth)
    np.testing.assert_array_equal(tracker.link_legs(points, guard_ends=True)[0], points)
    guided, _ = tracker.link_legs(points, guard_ends=True, left_ankle=truth[0, 12])
    np.testing.assert_array_equal(guided, truth)
    with pytest.raises(ValueError):
        tracker.link_legs(points, left_ankle=[np.nan, 0])


def test_depth_and_anchor_can_reverse_an_entire_path(tracker):
    truth = trajectory()
    truth[:, 8:10, 1] = [41, 40]
    reversed_labels = truth.copy()
    reversed_labels[:, 10:16] = truth[:, [11, 10, 13, 12, 15, 14]]
    np.testing.assert_array_equal(tracker.link_legs(reversed_labels)[0], reversed_labels)
    np.testing.assert_array_equal(tracker.link_legs(reversed_labels, depth=True)[0], truth)
    guided, _ = tracker.link_legs(reversed_labels, left_ankle=[33.1, 80.2])
    np.testing.assert_array_equal(guided, truth)
