from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def model(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import score_boot_projection

    return score_boot_projection


@pytest.mark.parametrize("azimuth,elevation", [(0, 0), (-77, 6), (62, -4)])
def test_view_change_preserves_pitch_and_order_of_axes(model, azimuth, elevation):
    from boot_joint import change_view
    from leg_track import camera

    p = 48 * camera(*np.deg2rad([azimuth, elevation]))
    leg = SimpleNamespace(proj=p)
    for correction in ([1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [-3.0, 2.0, 0.04]):
        new = change_view([leg], correction)[0]
        expected = (
            48
            * (1 + correction[2])
            * camera(*np.deg2rad([azimuth + correction[0], elevation + correction[1]]))
        )
        np.testing.assert_allclose(new.proj, expected, atol=1e-10)
    np.testing.assert_array_equal(leg.proj, p)


def test_swapping_camera_does_not_change_ankles_or_local_rotation(model):
    from leg_track import camera
    from scipy.spatial.transform import Rotation

    original = model.projection(40 * camera(0.7, 0.14))
    view = model.projection(52 * camera(-0.4, 0.09))
    rotation = Rotation.from_euler("x", 0.2).as_matrix()
    parts = [(np.array([i, 10, 5]), original.T, rotation.T @ original.T) for i in [3, 20]]
    _, updated = model.intervention(([], parts), original, {"camera": view}, True, False, False)
    for (a, shin, foot), p in zip(updated, parts, strict=True):
        np.testing.assert_array_equal(a, p[0])
        np.testing.assert_allclose(shin, view.T, atol=1e-10)
        np.testing.assert_allclose(foot, rotation.T @ view.T, atol=1e-10)


def test_exact_mesh_is_relative_to_each_ankle_and_rejects_mixed_faces(model):
    ids = np.repeat(np.arange(4), 3)
    ankles = np.array([[1.0, -2.0, 3.0], [4.0, 5.0, 6.0]])
    verts = np.arange(36).reshape(12, 3) * 0.1
    faces = np.arange(12).reshape(4, 3)
    data = dict(ankles=ankles, x_bone=ids, x_rest=verts, x0=faces[:2], x1=faces[2:])
    mesh = model.local_mesh(data, "x")
    parts = [(a, np.eye(3), np.eye(3)) for a in ankles]
    np.testing.assert_allclose(model.project_mesh(mesh, ([], parts)), verts, atol=1e-10)
    ids[0] = 1
    with pytest.raises(ValueError):
        model.local_mesh(data, "x")


def test_factorial_average_splits_pair_interaction(model):
    scores = {model.key(c): 0.7 + 0.12 * c[0] * c[1] + 0.1 * c[2] for c in model.CASES}
    effects = model.contributions(scores)
    assert effects == pytest.approx(dict(mesh=0.06, camera=0.06, rotation=0.1, ankle=0.0))
    assert sum(effects.values()) == pytest.approx(0.22)


def test_shell_fallback_does_not_refine_solids(model, monkeypatch):
    import boot_joint

    mask = np.ones((3, 4, 4))
    prev = dict(selected=mask, decision=dict(chosen="shell"))
    monkeypatch.setattr(boot_joint.boot_solids, "coverage", lambda *a, **kw: prev)
    result = boot_joint.coverage([], [], None, None, source=None, targets=None)
    assert result["selected"] is mask
    assert result["decision"]["chosen"] == "shell"


def test_new_rider_is_bound_to_both_rigid_parts(model):
    from loft_boots import pair

    joints = {}
    for side, x in zip("LR", (0.18, -0.18)):
        joints["foot." + side] = [x, 0, 0.07]
        joints["lowerleg01." + side] = [x, 0, 0.47]
    vertices, faces, groups = pair("rider", joints)
    assert len(groups) == 4
    assert sorted(i for group in groups.values() for i in group) == list(range(len(vertices)))
    assert all(len(set(face)) == len(face) for face in faces)


def test_transition_error_ignores_static_misses_but_counts_reversed_motion_twice(model):
    # The first pixel stays missing. The second changes from a spill to a miss.
    previous = np.array([-1, 1, 0], np.int8)
    current = np.array([-1, -1, 1], np.int8)
    assert model.transition_error(previous, current) == 3
