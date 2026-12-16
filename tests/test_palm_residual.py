from pathlib import Path

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def residual(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import palm_residual

    return palm_residual


def test_correction_inverts_signed_error_through_angle_wrap(residual):
    start = [18, 30, -10, 0.1, 4, -7]
    truth = dict(origin=[19, 28, 4], axes=[[-20, -0.2, 0]])
    change = residual.error(start, truth, 100)[None]
    assert 0 < change[0, 2] < 0.03
    np.testing.assert_allclose(residual.correct([start], change, 100), [[19, 28, -20, -0.2, 4, -7]])
    position = residual.correct([start], change, 200, turn=False, stretch=False)
    np.testing.assert_allclose(position, [[20, 26, -10, 0.1, 4, -7]])
    turned = residual.correct([start], change, 100, stretch=False)
    np.testing.assert_allclose(turned[0, 2:4], [-10, -0.1])


def test_features_depend_on_alpha_and_ignore_reference_length(residual):
    a = Image.new("RGBA", (100, 100), (20, 40, 120, 255))
    b = Image.new("RGBA", a.size, (1, 2, 3, 255))
    x = residual.features([0, 0, 3, 4, 1, -8], [10, 4], [4, 3], a)
    y = residual.features([0, 0, 9, 12, 1, -8], [10, 4], [12, 9], b)
    np.testing.assert_allclose(x, y)
    assert 0 < x[-144:].mean() < 0.5
    b.putalpha(0)
    z = residual.features([0, 0, 9, 12, 1, -8], [10, 4], [12, 9], b)
    assert not z[11:].any()
    with pytest.raises(ValueError):
        residual.features([0, 0, 3, 4, 1, -8], [10, 4], [0, 0], a)


def test_distant_poses_revert_to_no_correction_even_with_duplicate_examples(residual):
    x = np.zeros((2, 3))
    model = residual.train(x, np.ones((2, 4)))
    near, far = residual.predict(model, [[0, 0, 0], [100, 100, 100]])
    np.testing.assert_allclose(near, residual.GAIN * 2 / (2 + residual.RIDGE))
    np.testing.assert_array_equal(far, np.zeros(4))


def test_diagnostic_isolates_grip_angle_and_length(residual):
    from check_residual import interventions

    p = [10, 11, 0, 5, 6, -7]
    changed = interventions(p, dict(origin=[1, 2, 0], axes=[[8, 0, 0]]))
    assert changed["residual"] == p
    assert changed["grip"] == [1, 2, 0, 5, 6, -7]
    assert changed["angle"] == [10, 11, 5, 0, 6, -7]
    assert changed["length"] == [10, 11, 0, 8, 6, -7]
    assert changed["grip_angle"] == [1, 2, 5, 0, 6, -7]
    assert changed["grip_axis"] == [1, 2, 8, 0, 6, -7]
