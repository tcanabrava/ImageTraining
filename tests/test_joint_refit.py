from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def refit(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import joint_refit

    return joint_refit


def test_only_interpolate_between_accepted_retries(refit):
    assert list(refit.intervals([0, 1, 2, 3, 4, 5, 6, 8, 9], [1, 3, 5, 6, 8])) == [(1, 3), (3, 5)]
    assert not list(refit.intervals([0, 1, 2], [1]))


@pytest.mark.parametrize("error", [0, 1, 2])
def test_bridge_preserves_roll_and_requires_strict_improvement(refit, monkeypatch, error):
    q = np.arange(60, dtype=float).reshape(6, 10)
    q[2:4, :3] += 1
    original = q.copy()

    def polish(rig, targets, seed):
        np.testing.assert_equal(seed, np.arange(60).reshape(6, 10))
        seed[2:4, :3] += error
        return seed

    monkeypatch.setattr(refit, "polish", polish)
    monkeypatch.setattr(refit, "outline_cost", lambda rig, target, p: p[0])
    result = refit.bridge(None, range(6), q, [(1, 4)])
    assert (result is q) == (error >= 1)
    np.testing.assert_equal(q, original)
    np.testing.assert_equal(result[:, 3:], original[:, 3:])


def test_control_matches_trajectory_and_preserves_fixed_joints(refit, monkeypatch):
    import skeleton_fit

    def quadratic(rig, target, q, scale):
        return 30 * np.eye(10), 30 * (q - target), 0

    monkeypatch.setattr(skeleton_fit, "step", quadratic)
    monkeypatch.setattr(refit, "step", quadratic)
    rng = np.random.default_rng(591)
    q = np.tile((refit.LOW + refit.HIGH) / 2, (7, 1))
    original = q.copy()
    targets = q + rng.normal(0, 0.05, q.shape)
    all_joints = refit.limited(None, targets, q, list(range(10)))
    expected = skeleton_fit.trajectory(None, targets, q)
    np.testing.assert_allclose(all_joints, expected, atol=1e-10)
    arm = refit.limited(None, targets, q, [0, 1, 2, 3])
    np.testing.assert_allclose(arm[:, :4], expected[:, :4], atol=1e-10)
    np.testing.assert_equal(arm[:, 4:], original[:, 4:])
    np.testing.assert_equal(q, original)


def test_refit_requires_original_frame_order_and_keeps_previous_estimates(refit, monkeypatch):
    import skeleton_fit

    frames = [np.full((8, 8), i, dtype=np.uint8) for i in [3, 12]]
    hashes = [sha256(a.tobytes()).hexdigest() for a in frames]
    clip = dict(input_hashes=["reference", *hashes], estimates={"shoulder": {}})
    monkeypatch.setattr(skeleton_fit, "Surface", lambda: None)
    monkeypatch.setattr(refit, "fit", lambda *args, **kwargs: {"guides": [1, 2]})
    with pytest.raises(ValueError, match="order changed"):
        refit.refit_track(clip, frames[::-1])
    result = refit.refit_track(clip, frames)
    assert result["estimates"] == {"shoulder": {}, "joint": {"guides": [1, 2]}}
    assert clip["estimates"] == {"shoulder": {}}


def test_steady_damps_abrupt_twist_without_relaxing_constant_roll(refit, monkeypatch):
    def quadratic(rig, target, q, scale):
        return 30 * np.eye(10), 30 * (q - target), 0

    monkeypatch.setattr(refit, "step", quadratic)
    q = np.tile((refit.LOW + refit.HIGH) / 2, (9, 1))
    q[:, 3] = 0.3
    active = list(range(10))
    np.testing.assert_allclose(refit.limited(None, q, q, active, wrist=20), q, atol=1e-10)
    targets = q.copy()
    targets[4, 3] = -0.5
    steady = refit.limited(None, targets, q, active, wrist=20)
    standard = refit.limited(None, targets, q, active)
    assert standard[4, 3] < steady[4, 3] < q[4, 3]
    backward = refit.limited(None, targets[::-1], q[::-1], active, wrist=20)
    np.testing.assert_allclose(steady, backward[::-1], atol=1e-10)


@pytest.mark.parametrize("angles", [[], [[0] * 9], [[np.nan] * 10]])
def test_invalid_track_rejected_before_projection(refit, angles):
    clip = {"estimates": {"shoulder": {"angles": angles}}}
    with pytest.raises(ValueError, match="ten angles"):
        refit.fit(None, clip, [np.zeros((4, 4))])


def test_selecting_a_method_only_runs_its_own_solve(refit, monkeypatch):
    calls = []

    class Rig:
        @staticmethod
        def guide(q):
            return q

    def restricted(rig, targets, seed, active, *, wrist):
        calls.append((len(active), "adaptive" if np.ndim(wrist) == 2 else wrist))
        return seed

    def original(rig, targets, seed):
        calls.append((10, 0.2))
        return seed

    monkeypatch.setattr(refit, "limited", restricted)
    monkeypatch.setattr(refit, "trajectory", original)
    monkeypatch.setattr(refit, "Rig", lambda *args: Rig())
    monkeypatch.setattr(refit, "Target", lambda frame: frame)
    clip = dict(
        estimates={"shoulder": dict(angles=[[0] * 10], changed=[])},
        shape=[0.5] * 4,
        camera=[],
        flagged=[],
    )
    expected = dict(joint=(10, 0.2), uniform=(10, 1), steady=(10, 20), arm=(4, 0.2), smoother=(4, 1))
    expected.update({m: (10, "adaptive") for m in refit.EVIDENCE_METHODS})
    monkeypatch.setattr(refit, "step", lambda *args: (np.eye(10), None, None))
    for name in refit.METHODS:
        calls.clear()
        result = refit.fit(None, clip, [None], method=name)
        assert calls == [expected[name]]
        assert "controls" not in result
    with pytest.raises(ValueError, match="method"):
        refit.fit(None, clip, [None], method="missing")


def test_wrist_evidence_removes_other_joint_explanations(refit):
    # The elbow can explain the entire first component of the wrist motion.
    jac = np.zeros((3, 10))
    jac[:, 2] = [2, 0, 0]
    jac[:, 3] = [12, 3, 4]
    assert refit.wrist_information(jac.T @ jac) == pytest.approx(25)
    jac[:, 3] = [100, 0, 0]
    assert refit.wrist_information(jac.T @ jac) == pytest.approx(0)
    assert refit.wrist_information(np.zeros((10, 10))) == 0


@pytest.mark.parametrize("method", ["adaptive", "pooled", "jerk", "pooled_jerk"])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 10])
def test_wrist_prior_is_symmetric_nonnegative_and_time_reversible(refit, method, n):
    info = np.linspace(0, 2000, n)
    h = refit.wrist_penalty(info, method)
    assert h.shape == (n, n)
    np.testing.assert_allclose(h, h.T, atol=1e-10)
    np.testing.assert_allclose(h, refit.wrist_penalty(info[::-1], method)[::-1, ::-1], atol=1e-10)
    assert np.linalg.eigvalsh(h).min() >= -1e-10
    np.testing.assert_allclose(h @ (0.25 + 0.1 * np.arange(n)), 0, atol=1e-10)


def test_pooled_control_preserves_total_weight_and_removes_location(refit):
    info = [1000, 0, 100, 1000, 1000]
    a = refit.wrist_penalty(info, "adaptive")
    b = refit.wrist_penalty(info, "pooled")
    assert a[0, 0] == 20
    assert a[-1, -1] < 2
    assert b[0, 0] == b[-1, -1]
    assert np.trace(a) == pytest.approx(np.trace(b))


def test_information_free_pass_matches_steady(refit, monkeypatch):
    def quadratic(rig, target, q, scale):
        return 30 * np.eye(10), 30 * (q - target), 0

    monkeypatch.setattr(refit, "step", quadratic)
    q = np.tile((refit.LOW + refit.HIGH) / 2, (6, 1))
    targets = q.copy()
    targets[3, 3] = 0.2
    active = list(range(10))
    prior = refit.wrist_penalty(np.zeros(len(q)), "adaptive")
    adaptive = refit.limited(None, targets, q, active, wrist=prior)
    fixed = refit.limited(None, targets, q, active, wrist=20)
    np.testing.assert_allclose(adaptive, fixed, atol=1e-10)


def test_jerk_does_not_penalize_constant_acceleration_beyond_unit_prior(refit):
    q = np.arange(7, dtype=float) ** 2
    delta = refit.wrist_penalty(np.zeros(len(q)), "jerk")
    assert q @ delta @ q == pytest.approx(np.sum(np.diff(q, n=2) ** 2))


def test_jerk_control_spreads_identical_weight_evenly(refit):

    info = [1000, 0, 100, 1000, 1000, 1000]
    local = refit.wrist_penalty(info, "jerk")
    flat = refit.wrist_penalty(info, "pooled_jerk")
    assert np.trace(local) == pytest.approx(np.trace(flat))
    assert local[0, 0] > local[-1, -1]
    assert flat[0, 0] == flat[-1, -1]
    for length in (1, 2, 3, 5):
        constant = [75] * length
        np.testing.assert_allclose(
            refit.wrist_penalty(constant, "pooled_jerk"), refit.wrist_penalty(constant, "jerk")
        )
