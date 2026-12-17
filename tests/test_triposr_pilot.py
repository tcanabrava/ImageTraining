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


@pytest.mark.parametrize("script", ["prepare-triposr.sh", "triposr.sbatch"])
def test_remote_stages_refuse_local_directory(tmp_path, script):
    (tmp_path / "pilot.json").write_text("{}")
    result = subprocess.run(
        ["bash", ROOT / "hpc" / script],
        cwd=tmp_path,
        env={"SCRATCH": str(tmp_path), "SLURM_SUBMIT_DIR": str(tmp_path)},
    )
    assert result.returncode != 0
    assert list(tmp_path.iterdir()) == [tmp_path / "pilot.json"]
