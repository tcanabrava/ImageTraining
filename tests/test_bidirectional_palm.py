from pathlib import Path

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def motion(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import bidirectional_palm

    return bidirectional_palm


def example(xs):
    poses, images = [], []
    for x in xs:
        im = Image.new("RGBA", (100, 100))
        im.paste((50, 50, 50, 255), (x, 20, x + 25, 50))
        images.append(im)
        poses.append([x, 35, 3, 4, 0, 10])
    return np.array(poses, dtype=float), images


@pytest.mark.parametrize(
    "xs,index",
    [
        ([10, 20, 30, 40, 41, 51, 61], 4),
        ([10, 20, 30, 40, 39, 29, 19], 3),
        ([10, 20, 30, 31, 41, 51, 61], 2),
    ],
)
def test_bad_endpoint_is_identified_from_either_direction(motion, xs, index):
    truth, images = example(xs)
    poses = truth.copy()
    poses[index, 0] += 5
    corrected = motion.repair(poses, images, [slice(None)])
    reverse = motion.repair(poses[::-1], images[::-1], [slice(None)])
    np.testing.assert_allclose(corrected, truth, atol=1e-10)
    np.testing.assert_allclose(corrected, reverse[::-1], atol=1e-10)
    assert poses[index, 0] == xs[index] + 5
    poses[:, 2:4] *= 2
    corrected[:, 2:4] *= 2
    np.testing.assert_allclose(motion.repair(poses, images, [slice(None)]), corrected, atol=1e-10)


def test_no_extrapolation_outside_clip_or_across_cut(motion):
    poses, images = example([10, 20, 30, 40, 41, 51, 61])
    poses[4, 0] += 6
    np.testing.assert_array_equal(motion.repair(poses, images, [slice(0, 4), slice(4, 7)]), poses)
    np.testing.assert_array_equal(motion.repair(poses, images[:1] * len(poses), [slice(None)]), poses)
    poses, images = example([10, 20, 30, 40, 50, 51])
    poses[-1, 0] += 6
    np.testing.assert_array_equal(motion.repair(poses, images, [slice(None)]), poses)


def test_signed_progress_and_repeated_frame(motion):
    _, images = example([10, 20, 30, 29, 19, 19])
    np.testing.assert_array_equal(motion.travel(images) / 60, [0, 10, 20, 19, 9, 9])


def test_slow_run_respects_playback_order_and_cuts(motion):
    from palm_pace import adapt

    truth, images = example([10, 20, 30, 40, 43, 45, 46])
    poses = truth.copy()
    poses[4, 0] += 4
    a = adapt(poses, images, [slice(None)])
    b = adapt(poses[::-1], images[::-1], [slice(None)])
    np.testing.assert_allclose(a, truth)
    np.testing.assert_allclose(a, b[::-1])
    np.testing.assert_array_equal(adapt(poses, images, [slice(0, 4), slice(4, 7)]), poses)


def test_reject_unsupported_shift_without_crossing_cuts(motion):
    from measure_bounded import bounded

    truth, _ = example([10, 20, 30, 40, 50, 60, 70])
    proposed = truth.copy()
    proposed[1, 0] += 12
    proposed[3, 0] += 8
    proposed[5, 1] += 7
    expected = truth.copy()
    expected[1] = proposed[1]
    result = bounded(truth, truth, proposed, [slice(0, 4), slice(4, 7)])
    np.testing.assert_array_equal(result, expected)


def test_repair_transfers_rotation_and_length_from_the_trusted_pose(motion):
    truth, images = example([10, 20, 30, 40, 41, 51, 61])
    angles = 0.01 * truth[:, 0]
    truth[:, 2:4] = 5 * np.column_stack((np.cos(angles), np.sin(angles)))
    poses = truth.copy()
    poses[4, 0] += 5
    poses[4, 2:4] = (2, 0)
    poses[4, 4:] = (-1, 4)
    corrected = motion.repair(poses, images, [slice(None)])
    np.testing.assert_allclose(corrected[4, :2], truth[4, :2])
    np.testing.assert_allclose(corrected[4, 2:4], truth[4, 2:4], atol=0.001)
    np.testing.assert_allclose(corrected[4, 4:], truth[4, 4:])
    np.testing.assert_allclose(np.linalg.norm(corrected[4, 2:4]), 5)


def test_coast_keeps_projected_length_and_corrects_through_third_step(motion):
    from palm_coast import coast

    truth, images = example([10, 20, 30, 40, 45, 48, 50])
    poses = truth.copy()
    poses[2, 2:4] = [5, 0]
    poses[3, 2:4] = 5 * np.array([np.cos(0.4), np.sin(0.4)])
    poses[4:, 0] += 6
    poses[4:, 2:4] = (6, 8)
    risk = [0.5] * 4 + [2.0] * 3
    corrected = coast(poses, poses, images, risk, [slice(None)])
    np.testing.assert_allclose(corrected[:, :2], truth[:, :2])
    np.testing.assert_allclose(corrected[-1, 2:4], 10 * np.array([np.cos(0.6), np.sin(0.6)]))
    np.testing.assert_array_equal(corrected[:4], poses[:4])
    np.testing.assert_array_equal(corrected[:, 4:], poses[:, 4:])
    assert poses[-1, 0] == 56


@pytest.mark.parametrize("reason", ["untrusted_anchor", "trusted_fit", "cut", "too_far", "reversal"])
def test_coast_abstains(motion, reason):
    from palm_coast import coast

    last = {"too_far": 52, "reversal": 46}.get(reason, 50)
    poses, images = example([10, 20, 30, 40, 45, 48, last])
    poses[-1, 0] += 7
    risk = [0.5] * 6 + [2.0]
    clips = [slice(None)]
    if reason == "untrusted_anchor":
        risk[3] = 2
    if reason == "trusted_fit":
        risk[-1] = 0.5
    if reason == "cut":
        clips = [slice(0, 4), slice(4, 7)]
    np.testing.assert_array_equal(coast(poses, poses, images, risk, clips), poses)


def test_matched_comparison_separates_tracker_and_correction_context(motion):
    from measure_restart import compare

    truth, images = example([10, 20, 30, 40, 41, 51, 61, 71])
    short = truth[:5].copy()
    short[-1, 0] += 5
    fits = compare(short, truth, images, np.zeros(5), np.zeros(8))
    assert all(v.shape == short.shape for v in fits.values())
    np.testing.assert_array_equal(fits["bounded_short"], short)
    np.testing.assert_allclose(fits["suffix_only"], truth[:5])
    np.testing.assert_allclose(fits["tracker_only"], truth[:5])
    np.testing.assert_array_equal(fits["bounded_long"], truth[:5])
    np.testing.assert_array_equal(fits["coast"], short)


def test_capping_stops_after_one_stride(motion):
    from palm_coast import coast

    poses, images = example([10, 20, 30, 40, 45, 48, 52])
    poses[-1, 0] = 57
    risk = [0.5] * 6 + [2.0]
    corrected = coast(poses, poses, images, risk, [slice(None)], cap=True)
    np.testing.assert_array_equal(corrected[:-1], poses[:-1])
    assert corrected[-1, 0] == 50
