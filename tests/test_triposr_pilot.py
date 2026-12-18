from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import triposr_pilot

    return triposr_pilot


def test_registration_at_true_neutral_axes(pilot):
    axes = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    grip = [12, 22]
    ref = dict(axes=axes.tolist(), grip=grip)
    vertices = [[x, y, z] for x in (-1, 1) for y in (-3, 3) for z in (-2, 2)]
    result = pilot.register(vertices, ref, (10, 20, 22, 28)) @ axes
    result[:, :2] += grip
    np.testing.assert_allclose(result.min(0), [10, 20, -2])
    np.testing.assert_allclose(result.max(0), [22, 28, 2])
    with pytest.raises(ValueError, match="Degenerate"):
        pilot.register([[1, 1, 1]], ref, (10, 20, 22, 28))


def test_condition_and_alpha_threshold(pilot):
    art = Image.new("RGBA", (16, 16))
    art.putpixel((5, 5), (100, 200, 30, 127))
    art.putpixel((6, 6), (110, 0, 20, 128))
    mask = Image.new("1", art.size)
    mask.putpixel((6, 6), 1)
    assert pilot.iou(art, mask) == 1
    crop = pilot.condition(art, (2, 2, 14, 10))
    assert crop.mode == "RGB" and crop.width == crop.height
    assert crop.getpixel((0, 0)) == (128, 128, 128)


@pytest.mark.parametrize(
    "script", ["prepare-triposr.sh", "triposr.sbatch", "triposr-cpu.sbatch", "triposr-audit.sbatch"]
)
def test_remote_stages_refuse_local_directory(tmp_path, script):
    (tmp_path / "pilot.json").write_text("{}")
    result = subprocess.run(
        ["bash", ROOT / "hpc" / script],
        cwd=tmp_path,
        env={"SCRATCH": str(tmp_path), "SLURM_SUBMIT_DIR": str(tmp_path)},
    )
    assert result.returncode != 0
    assert list(tmp_path.iterdir()) == [tmp_path / "pilot.json"]


@pytest.fixture
def registration(pilot):
    pytest.importorskip("scipy")
    import mesh_registration

    return mesh_registration


def test_grip_ray_separates_guard_from_handle(registration):
    # The ray hits the diagonal of each quad, so both adjacent triangles report it.
    xy = [(-2, -2), (2, -2), (2, 2), (-2, 2)]
    vertices = np.array([[x, y, z] for z in (-15, -13, -5, 5) for x, y in xy], dtype=float)
    faces = np.array([[i, i + j, i + j + 1] for i in range(0, 16, 4) for j in (1, 2)])
    assert registration.grip_depths(vertices, faces) == (-5, 0)
    assert registration.grip_depths(vertices, faces[::-1, ::-1]) == (-5, 0)
    assert registration.grip_depths(vertices + [10, 0, 0], faces) is None


def test_ray_interpolates_sloping_faces(registration):
    xy = [(-2, -1), (2, -1), (0, 3)]
    vertices = np.array([[x, y, z + x + y] for z in (4.0, 7.0) for x, y in xy])
    faces = np.array([[0, 1, 2], [3, 4, 5], [0, 0, 1]])
    assert registration.grip_depths(vertices, faces) == (5.5, 5.5)


def test_open_mesh_without_ray_keeps_original_fit(registration):
    points = np.array([[5.0, 0, 0], [6, 0, 1], [6, 1, 2]])
    ref = dict(axes=np.eye(3), grip=[7, 7])
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[6:9, 6:9] = 255
    estimates = registration.variants(points, np.array([[0, 1, 2]]), ref, mask)
    for result in estimates.values():
        np.testing.assert_array_equal(result, points)
    with pytest.raises(ValueError, match="triangles"):
        registration.variants(points, np.array([[0, 1, 3]]), ref, mask)


def test_axis_search_and_depth_preserve_source_projection(pilot):
    pytest.importorskip("scipy")
    from audit_triposr import orientations, flatten

    axes = list(orientations())
    assert len({a.tobytes() for a in axes}) == 24
    assert all(np.linalg.det(a) == pytest.approx(1) for a in axes)
    a = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
    v = np.random.default_rng(42).normal(size=(30, 3))
    for s in (0, 0.1, 1):
        changed = flatten(v, dict(axes=a), s)
        np.testing.assert_allclose((changed @ a)[:, :2], (v @ a)[:, :2], atol=1e-12)
        np.testing.assert_allclose(changed[:, 2], s * v[:, 2])
