from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def refinement(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import foot_refinement

    return foot_refinement


def test_distinct_limb_seeds_preserve_previous_fit(refinement):
    base = np.zeros((2, 4))
    seeds = np.zeros((4, 2, 4))
    seeds[:, 0, 0] = [8, 8, 8, -8]
    seeds[:, 1, 0] = [16, 8, 0, -8]
    left, right = refinement.expand(base, seeds, refinement.grid([0, 0, 3, 0]), 2)
    for options, expected in ((left, {0, 8, -8}), (right, {0, 16, 8})):
        np.testing.assert_array_equal(options[0], base[0])
        assert len(np.unique(options, axis=0)) == len(options) == 7
        assert set(options[:, 0]) == expected


def test_trajectory_can_reject_a_single_better_outline(refinement):
    angles = np.zeros((3, 2, 2, 4))
    angles[:, 1, 1, 2] = 24
    costs = np.array([[0, 10], [0.1, 0], [0, 10]])
    independent = refinement.select(angles, costs, weight=0)
    assert independent[1, 1, 2] == 24
    np.testing.assert_array_equal(refinement.select(angles, costs), angles[:, 0])
    np.testing.assert_array_equal(refinement.select(angles[:2], costs[:2]), independent[:2])


def test_ankle_pitch_moves_only_the_toe_and_preserves_input(refinement):
    from moving_legs import SideLeg

    rest = np.array([[0, 0, 1], [0, 0, 0.6], [0, 0, 0.2], [0, -0.2, 0.1]])
    template = dict(
        joints=np.stack([rest + [x, 0, 0] for x in (0.1, -0.1)]),
        xyz=rest.copy(),
        weights=np.eye(3)[[0, 1, 2, 2]],
        faces=np.array([[0, 1, 2]]),
    )
    q = np.zeros((18, 2))
    q[8:16] = template["joints"].transpose(1, 0, 2).reshape(-1, 3)[:, [0, 2]] * [50, -50] + [48, 80]
    legs = [SideLeg(template, None, q, i) for i in range(2)]
    before = q.copy()
    delta = np.array([3, -2])
    frame = (legs, delta, np.zeros((2, 4)), q)
    angles = np.zeros((1, 2, 4))
    angles[0, 1, 2] = 25
    updated = refinement.apply_angles([frame], angles)[0][-1]
    np.testing.assert_allclose(updated[8:15], q[8:15] + delta)
    assert np.linalg.norm(updated[15] - q[15] - delta) > 1
    np.testing.assert_array_equal(updated[:8], q[:8])
    np.testing.assert_array_equal(q, before)
    old = legs[0].proj.copy()
    heights = refinement.sole_offsets(frame, angles)
    np.testing.assert_allclose(heights[0, 0], 7, atol=1e-4)
    assert heights[0, 1] < heights[0, 0]
    np.testing.assert_array_equal(legs[0].proj, old)
