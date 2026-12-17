from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


@pytest.fixture
def solver(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import skeleton_fit

    return skeleton_fit


def test_forearm_length_and_roll(solver):
    points = np.zeros((16, 3))
    points[2:5] = [[0, 0, 1], [1, 0, 1], [2, 0, 1]]
    points[-1] = [1, 0, 0]
    q = np.zeros((3, 10))
    q[1:, 2] = np.pi / 2
    q[2, 3] = np.pi / 3
    tr = solver.transforms(points, q)[:, 2:5]
    joints = (tr[:, :, :, :3] @ points[2:5, :, None])[..., 0] + tr[:, :, :, 3]
    np.testing.assert_allclose(joints[0], points[2:5])
    np.testing.assert_allclose(joints[1:, 2], [[1, 1, 1]] * 2)
    np.testing.assert_allclose(np.linalg.norm(np.diff(joints, axis=1), axis=2), 1)
    assert not np.allclose(tr[1, 2], tr[2, 2])


def test_alpha_only_and_subpixel_edges(solver):
    for bad in [np.zeros((16, 16)), np.full((16, 16), 255), np.full((12, 8), 255)]:
        with pytest.raises(ValueError):
            solver.Target(bad)
    alpha = np.zeros((16, 16), np.uint8)
    alpha[3:12, 4:9] = 255
    alpha[3:12, 3] = 64
    outline = solver.Target(alpha).xy
    assert min(outline[:, 0]) == pytest.approx(4 - 64 / 255)
    assert max(outline[:, 0]) == 9


def test_projection_and_neutral_marks(solver):
    matrix, offset = solver.project([0.3, -0.05, 120, 7, 9])
    np.testing.assert_allclose(matrix @ matrix.T, np.eye(2) * 120**2, atol=1e-10)
    np.testing.assert_equal(offset, [7, 9])
    pytest.importorskip("torch")
    from measure_skeleton import pose

    guide = [[2, 3, 7], [0, -5, 0], [5, 0, 0], [0, 0, 5]]
    result = pose(guide, guide, [9, 20], [0, -33])
    np.testing.assert_allclose(result[:5], [9, 20, 0, -33, 0])


def test_temporal_cost_is_symmetric_and_preserves_input(solver, monkeypatch):
    rng = np.random.default_rng(16)
    q = rng.uniform(-0.2, 0.2, (7, 10))
    q[:, 2] = 0.3
    q[:, 6] = -0.3
    original = q.copy()

    def quadratic(rig, target, angles, scale):
        return np.eye(10) * 100, 100 * (angles - target), 0

    monkeypatch.setattr(solver, "step", quadratic)
    forward = solver.trajectory(None, original, q, regularize=True)
    backward = solver.trajectory(None, original[::-1], q[::-1], regularize=True)
    np.testing.assert_allclose(forward, backward[::-1], atol=1e-10)
    np.testing.assert_equal(q, original)
    assert np.linalg.norm(np.diff(forward, n=2, axis=0)) < np.linalg.norm(np.diff(q, n=2, axis=0))


@pytest.mark.skipif(not shutil.which("g++"), reason="C++ compiler unavailable")
def test_contour_cancels_occluded_surface(solver, tmp_path, monkeypatch):
    cpp = Path(solver.__file__).with_name("skeleton_edges.cpp")
    subprocess.run(
        ["g++", "-std=c++17", "-shared", "-fPIC", str(cpp), "-o", str(tmp_path / "edges.so")], check=True
    )
    monkeypatch.setattr(solver, "ROOT", tmp_path)
    # Two boxes, one entirely inside the other in projection.
    triangles = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ]
    )
    faces = np.vstack([triangles, triangles + 8])
    reversed_face = faces.copy()
    reversed_face[0] = reversed_face[0, ::-1]
    with pytest.raises(ValueError):
        solver.edges(reversed_face)
    (tmp_path / "model").mkdir()
    for i in range(81):
        np.savez(
            tmp_path / f"model/{i}.npz", points=np.full((32, 3), i), faces=faces, weights=np.ones((16, 11))
        )
    surface = solver.Surface()
    np.testing.assert_equal(surface.shape([0, 0, 0, 0]), np.full((32, 3), 40))
    np.testing.assert_equal(surface.shape([-1, -1, -1, 0.5]), np.full((32, 3), 1.5))
    box = np.array([[2, 2], [14, 2], [14, 14], [2, 14]] * 2)
    xy = np.vstack([box, (box - 8) / 2 + 8])
    p, n, *_ = surface.contour(xy, 16)
    assert len(p) == 48
    np.testing.assert_allclose(((p - 8) * n).sum(1), 6)
