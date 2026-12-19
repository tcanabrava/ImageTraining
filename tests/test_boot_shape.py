from collections import Counter
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def models(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import boot_solids

    return boot_solids


@pytest.mark.parametrize("design", ["block", "point", "flare", "armor"])
def test_independent_boot_is_closed_and_bound_once(models, design):
    from loft_boots import pair

    joints = {}
    for side, sign in zip("LR", (1, -1)):
        joints["foot." + side] = [sign * 0.18, -0.02, 0.07]
        joints["lowerleg01." + side] = [sign * 0.14, -0.03, 0.47]
    vertices, faces, groups = pair(design, joints)
    assert sorted(i for group in groups.values() for i in group) == list(range(len(vertices)))
    edges = Counter((a, b) for face in faces for a, b in zip(face, face[1:] + face[:1]))
    assert all(count == 1 and edges[b, a] == 1 for (a, b), count in edges.items())
    shifted, _, _ = pair(design, joints, 0.04)
    for bone, indices in groups.items():
        delta = (np.array(shifted) - vertices)[indices]
        np.testing.assert_allclose(delta[:, 0], 0.04 if bone.endswith("L") else -0.04)
        np.testing.assert_allclose(delta[:, 1:], 0)


def test_ankle_pitch_rotates_only_shoe(models):
    from moving_legs import SideLeg

    leg = SideLeg.__new__(SideLeg)
    leg.proj = np.array([[45, 0, 0], [0, 0, -45]])
    leg.rest = np.array([[0, 0, 1], [0, 0, 0.5], [0, 0, 0.1], [0, -0.2, 0.03]])
    leg.q = leg.rest @ leg.proj.T + [48, 84]
    leg.weights = np.eye(3)
    leg.basis = leg.prepare(leg.rest[:3])
    new = np.array([0, 0, 35, 0])
    ankle, shin, foot = models.frame(leg, new, np.array([2, 3]))
    neutral = models.frame(leg, np.zeros(4), np.zeros(2))
    np.testing.assert_allclose(ankle - neutral[0], [2, 3, 0])
    np.testing.assert_array_equal(shin, neutral[1])
    assert not np.allclose(foot, neutral[2])
    np.testing.assert_allclose(
        ankle[:2] + (leg.rest[3] - leg.rest[2]) @ foot[:, :2], leg.project(new[None])[1][0, 3] + [2, 3]
    )


@pytest.mark.parametrize("cost,chosen", [(0.0, "solid"), (1.0, "shell"), (1.5, "shell")])
def test_one_decision_per_reference_and_ties_keep_shell(models, monkeypatch, cost, chosen):
    monkeypatch.setattr(models, "fit_shells", lambda *a: {"depth_shift": None})
    monkeypatch.setattr(models, "bare", lambda *a: [])
    monkeypatch.setattr(models, "visible", lambda *a: np.zeros((1, 1)))
    monkeypatch.setattr(models, "fit", lambda *a: (None, cost))
    monkeypatch.setattr(models, "bodies", lambda *a: None)
    monkeypatch.setattr(models, "cover", lambda *a: np.ones((1, 1)))
    result = models.coverage([], [(None, None, None, None)] * 3, np.ones((1, 1)), None)
    assert result["decision"]["chosen"] == chosen
    np.testing.assert_array_equal(result["selected"], np.full((3, 1, 1), chosen == "solid"))


def test_binary_reference_stays_on_same_pixel_grid(models):
    from score_boot_shape import pixel_art

    art = np.zeros((96, 96, 4))
    art[12:14, 3:5, 3] = 1
    binary = pixel_art(art, 48)
    assert binary.shape == art.shape
    assert binary[..., 3].sum() == 8
    assert np.all(binary[12:14, 2:6] == 1)
    np.testing.assert_array_equal(pixel_art(art, 96)[..., 3], art[..., 3])
