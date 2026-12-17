from pathlib import Path
import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import palm_gripgate

    return palm_gripgate


def test_reversal_swaps_candidates_and_preserves_correction(gate):
    rng = np.random.default_rng(42)
    f = np.array([[x, 36.0, 5.0, 4.0, 0.05, 2.0] for x in (11, 16, 24, 29, 30)])
    b = f + rng.normal(0, 0.6, f.shape)
    p = (f + b) / 2
    images = [Image.new("RGBA", (64, 64), (70, 70, 70, 50 * i)) for i in range(len(f))]
    risk = rng.random(len(p))
    args = (f, b, p, images, risk, [20, 35], [5, 4])
    a = gate.describe(*args)
    r = gate.describe(b[::-1], f[::-1], p[::-1], images[::-1], risk[::-1], args[-2], args[-1])
    np.testing.assert_allclose(a[0], r[0][::-1, ::-1])
    np.testing.assert_allclose(a[1], r[1][::-1])
    model = gate.train(a, (p[:, :2] + [1.0, 2.0]) / 64, steps=2)
    results = gate.positions(model, a)
    rev = gate.positions(model, r)
    for k in ("gate", "static", "geometry", "grip_residual"):
        np.testing.assert_allclose(results[k], rev[k][::-1], atol=1e-7)
    actual = gate.refine(model["grip_residual"], *args)
    np.testing.assert_allclose(actual[:, :2], 64 * results["grip_residual"])
    np.testing.assert_array_equal(actual[:, 2:], p[:, 2:])
    assert actual[-1, 0] > p[-1, 0]


def test_best_blend_limits_projection_to_segment(gate):
    from train_palm_gripgate import oracle

    first = np.zeros((4, 2))
    other = np.array([[4, 0], [4, 0], [4, 0], [0, 0]])
    target = np.array([[2, 3], [-1, 0], [5, 0], [3, 4]])
    np.testing.assert_allclose(oracle(first, other, target), [3, 1, 1, 5])
    np.testing.assert_allclose(oracle(other, first, target), [3, 1, 1, 5])


def test_repeated_disappearance_cannot_enter_primary_result(gate):
    from report_gripgate import classify

    assert classify([True] * 5 + [False, True, False], 2) == ([3, 4], [6])
    assert classify([True] * 3 + [False, True, False], 2) == ([], [4])
    assert classify([True] * 6, 2) == ([], [])
    with pytest.raises(ValueError):
        classify([True, False, True, True], 2)


def test_exit_pair_changes_only_wrist_after_branch(gate):
    cfg = gate.read(gate.CONFIG)
    start = cfg["branch"] + 1
    for name in cfg["motions"]:
        if name.endswith("reverse"):
            twin = name.removesuffix("reverse") + "continue"
            for field in ("motions", "timing", "controls"):
                assert cfg[field].get(name) == cfg[field].get(twin)
            a, b = cfg["wrist"][name], cfg["wrist"][twin]
            assert len(a) == len(b) == cfg["phases"]
            assert a[:start] == b[:start] and a[start - 1] == 0
            assert a[start - 2] * a[start] > 0
            np.testing.assert_array_equal(a[start:], -np.array(b[start:]))


def test_rig_diagnostic_keeps_length_except_in_axis_control(gate):
    from report_gripgate import substitute

    guide = dict(origin=[1, 2, 0], axes=[[0, -7, 0]])
    pose = [4, 5, 3, 0, 0.1, 1]
    fits = substitute(pose, guide)
    np.testing.assert_allclose(fits["true_grip"], [1, 2, 3, 0, 0.1, 1])
    np.testing.assert_allclose(fits["true_angle"], [4, 5, 0, -3, 0.1, 1])
    np.testing.assert_allclose(fits["true_grip_angle"], [1, 2, 0, -3, 0.1, 1])
    np.testing.assert_allclose(fits["true_grip_axis"], [1, 2, 0, -7, 0.1, 1])


def test_relative_rig_projection_preserves_the_original_affine_map(gate):
    from report_gripgate import rig_pose, project_basis
    from refine_palm import projected_guide, two_mark_source

    neutral = dict(origin=[1, 2, 0], axes=[[8, 2, 0], [1, -3, 0], [0, 1, 0]])
    target = dict(origin=[10, 5, 0], axes=[[-2, 4, 0], [1, -4, 0], [0, 2, 0]])
    guide = projected_guide(rig_pose(neutral, target))
    assert guide["origin"] == target["origin"][:2]
    expected = project_basis(neutral) @ np.linalg.inv(project_basis(target))
    actual = project_basis(two_mark_source(neutral)) @ np.linalg.inv(project_basis(guide))
    np.testing.assert_allclose(actual, expected)
