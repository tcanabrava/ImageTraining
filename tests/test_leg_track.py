from itertools import product
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


@pytest.fixture
def tracker(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import leg_track

    return leg_track


def test_temporal_path_matches_exhaustive_search(tracker):
    rng = np.random.default_rng(42)
    a = rng.integers(-10, 11, (5, 3, 2, 3))
    scores = rng.random((5, 3))

    def energy(path):
        poses = a[np.arange(5), path].cumsum(-1)
        return scores[np.arange(5), path].sum() + 0.001 * (np.diff(poses, n=2, axis=0) ** 2).sum()

    expected = min(product(range(3), repeat=5), key=energy)
    np.testing.assert_array_equal(tracker.path_indices(a, scores, 0.001), expected)
    np.testing.assert_array_equal(tracker.path_indices(a, scores, 0), scores.argmin(1))
    np.testing.assert_array_equal(tracker.path_indices(a[:2], scores[:2], 1), scores[:2].argmin(1))


def test_registration_and_mirrored_skinning(tracker):
    leg = np.array([[0.1, 0, 0.9], [0.13, 0, 0.5], [0.17, 0, 0.1], [0.14, -0.12, 0.06]])
    joints = np.stack([leg, leg * [-1, 1, 1]])
    template = dict(joints=joints, xyz=leg, weights=np.eye(3)[[0, 1, 2, 2]], faces=[[0, 1, 2]])
    projection = 47 * tracker.camera(-1.3, 0.1)
    q = np.zeros((18, 2))
    q[8:16] = (joints.transpose(1, 0, 2).reshape(-1, 3) @ projection.T) + [48, 88]
    legs = [tracker.Leg(template, None, q, i) for i in range(2)]
    angles = np.array([[0, 0, 0], [20, -30, 10]])
    for model in legs:
        np.testing.assert_allclose(model.proj, projection, atol=1e-6)
        xy, pose = model.project(angles)
        np.testing.assert_allclose(xy, pose, atol=1e-6)
        np.testing.assert_allclose(pose[0], model.q, atol=1e-6)
        assert np.linalg.norm(pose[1, 2] - pose[0, 2]) > 1
    with pytest.raises(ValueError, match="nonempty"):
        tracker.track(template, None, q, np.zeros((2, 96, 96)))


def test_projected_triangles_clip_and_overlap(tracker, tmp_path):
    if not shutil.which("g++"):
        pytest.skip("needs g++")
    source = Path(tracker.__file__).with_name("leg_raster.cpp")
    lib = tmp_path / "test.so"
    subprocess.run(["g++", "-shared", "-fPIC", source, "-o", lib], check=True)
    draw = tracker.rasterizer(lib)
    points = np.array([[-2, 1], [4.5, 1], [4.5, 5], [-2, 5]])
    faces = [[0, 1, 2], [0, 2, 3], [2, 1, 0]]
    masks = draw(np.stack([points, points + [100, 0]]), faces)
    assert masks[0].sum() == 18
    assert masks[1].sum() == 0
    with pytest.raises(ValueError, match="mesh"):
        draw(points[None], [[0, 1, 4]])


def test_overlapping_boot_parts_conserve_visible_color(tracker):
    from boot_overlap import near_profile, reference_parts, transfer

    q = np.zeros((18, 2))
    q[10:16] = [[14, 8], [17, 8], [14, 20], [17, 20], [20, 21], [23, 21]]
    art = np.zeros((32, 32, 4))
    art[15:23, 11:24] = [0.7, 0.3, 0, 0.75]
    parts = reference_parts(art, q)
    assert near_profile(q)
    assert np.minimum(*parts)[..., 3].sum() > 0
    for rotate in (False, True):
        np.testing.assert_allclose(transfer(parts, q, q, rotate), art)
        p = q.copy()
        p[10:16:2] -= [6, 0]
        placed = transfer(parts, q, p, rotate)
        assert placed[..., 3].sum() > art[..., 3].sum()
        assert (placed[..., 0] <= placed[..., 3]).all()
