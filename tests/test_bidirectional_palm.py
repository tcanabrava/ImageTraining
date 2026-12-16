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
