from itertools import product
from pathlib import Path
import numpy as np
import pytest


@pytest.fixture
def elbow(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import elbow_fit

    return elbow_fit


@pytest.mark.parametrize("frames", [1, 2, 3, 6])
def test_dynamic_program_matches_exhaustive_search(elbow, frames):
    rng = np.random.default_rng(942 + frames)
    poses = rng.normal(0, 0.12, (frames, 3, 10))
    costs = rng.uniform(0, 10, (frames, 3))

    def energy(path):
        joints = poses[np.arange(frames), path, :4]
        speed = np.diff(joints, axis=0)
        accel = np.diff(speed, axis=0)
        return (
            costs[np.arange(frames), path].sum()
            + (speed**2 @ elbow.SPEED).sum()
            + (accel**2 @ elbow.ACCEL).sum()
        )

    best = min(product(range(3), repeat=frames), key=energy)
    np.testing.assert_equal(elbow.select(poses, costs), best)
    np.testing.assert_equal(elbow.select(poses[::-1], costs[::-1]), best[::-1])


def test_later_frame_breaks_elbow_tie(elbow):
    poses = np.zeros((4, 2, 10))
    poses[:, 1, 2] = 0.28
    costs = np.zeros((4, 2))
    costs[0, 1] = 1
    costs[-1, 0] = 5
    np.testing.assert_equal(elbow.select(poses[:-1], costs[:-1]), [0, 0, 0])
    np.testing.assert_equal(elbow.select(poses, costs), [1, 1, 1, 1])


def test_refinement_preserves_other_bones_and_reverses(elbow, monkeypatch):
    def quadratic(rig, target, q, width):
        return 100 * np.eye(10), 100 * (q - target), 0.0

    monkeypatch.setattr(elbow, "step", quadratic)
    rng = np.random.default_rng(171)
    initial = rng.normal(0, 0.03, (8, 10))
    initial[:, 2] = 0.4
    before = initial.copy()
    targets = initial.copy()
    targets[3, 2] = -0.5
    forward = elbow.polish(None, targets, initial)
    backward = elbow.polish(None, targets[::-1], initial[::-1])
    np.testing.assert_equal(initial, before)
    np.testing.assert_equal(initial[:, 4:], forward[:, 4:])
    np.testing.assert_allclose(forward, backward[::-1], atol=1e-10)
    assert np.all(forward[:, 2] >= 0)
    assert 0 < forward[3, 2] < initial[3, 2]


def test_candidates_preserve_baseline_and_respect_joint_limits(elbow, monkeypatch):
    def stationary(rig, target, q, width):
        return np.eye(10), np.zeros(10), 0

    monkeypatch.setattr(elbow, "step", stationary)
    monkeypatch.setattr(elbow, "outline_cost", lambda rig, target, q: q[2])
    for start in [4, 106]:
        q = np.deg2rad([0, 5, start, 4, 0, 9, -35, 7, 10, -10])
        original = q.copy()
        poses, costs = elbow.proposals(None, None, q)
        np.testing.assert_equal(poses[0], original)
        np.testing.assert_equal(q, original)
        np.testing.assert_allclose(
            np.rad2deg(costs), np.clip(start + np.array([0, -24, -11, 0, 11, 24]), 0, 110)
        )
        np.testing.assert_equal(poses[1:, 3], np.zeros(5))
        np.testing.assert_equal(poses[:, 4:], np.tile(original[4:], (6, 1)))


def test_solver_rejects_changed_images_before_fitting(elbow, tmp_path):
    from PIL import Image
    from hashlib import sha256
    import solve_elbow

    png = tmp_path / "body.png"
    alpha = np.zeros((8, 8), dtype=np.uint8)
    clip = dict(input_hashes=[sha256(alpha.tobytes()).hexdigest()])
    alpha[3:6, 3:6] = 255
    im = Image.new("RGBA", (8, 8))
    im.putalpha(Image.fromarray(alpha))
    im.save(png)
    with pytest.raises(ValueError, match="silhouettes changed"):
        solve_elbow.solve((clip, [png]))


def test_shoulder_retry_uses_the_best_cost_relative_to_clip(elbow):
    import shoulder_fit

    costs = np.array([[10, 90], [20, 120], [11, 10], [21, 52], [9, 9]])
    np.testing.assert_equal(shoulder_fit.flagged(costs), [3])
    np.testing.assert_equal(shoulder_fit.flagged(costs * 30), [3])


def test_small_shoulder_gains_are_rejected_and_body_is_preserved(elbow, monkeypatch):
    import shoulder_fit

    q = np.zeros(10)
    q[2] = 0.5

    def trial(rig, target, pose, steps, width):
        pose[6:] = 1
        return 0, pose

    def cost(rig, target, pose):
        assert np.array_equal(pose[4:], q[4:])
        return 100 if np.array_equal(pose, q) else target

    monkeypatch.setattr(shoulder_fit, "refine", trial)
    monkeypatch.setattr(shoulder_fit, "outline_cost", cost)
    np.testing.assert_equal(shoulder_fit.restart(None, 75, q), q)
    assert not np.array_equal(shoulder_fit.restart(None, 74, q), q)


def test_only_bridge_contiguous_flagged_intervals(elbow):
    from probe_shoulder_gap import gaps

    assert list(gaps([1, 2, 3, 4, 5, 6, 9], [2, 5, 6, 9])) == [(2, 5)]
    assert list(gaps([0, 1, 2], [1])) == []
