from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def visibility(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import boot_visibility

    return boot_visibility


def test_depth_test_resolves_crossings_independently_of_order(visibility, tmp_path):
    if not shutil.which("g++"):
        pytest.skip("Needs the C++ rasterizer")
    visibility.build(tmp_path)
    draw = visibility.painter(tmp_path / "depth.so")
    tri = np.array([[10, 10, 0], [30, 10, 0], [10, 30, 0]], float)
    faces = np.array([[0, 1, 2]])
    leg = (tri, faces, 0)
    boot = (tri + [0, 0, -1], faces, 1)
    behind = (tri + [0, 0, 1], faces, 1)
    assert draw([leg, boot])[12, 12] == 1
    assert draw([boot, leg])[12, 12] == 1
    assert draw([leg, behind])[12, 12] == 0
    assert draw([behind, leg])[12, 12] == 0
    assert draw([boot, leg])[0, 0] == 0
    with pytest.raises(ValueError):
        draw([(tri, faces + 1, 1)])


def test_composite_keeps_existing_colors_and_extends_added_support(visibility):
    image = Image.new("RGBA", (3, 1))
    image.putpixel((0, 0), (234, 19, 83, 255))
    result = visibility.composite(image, np.array([[0, 1, 0]], float))
    assert result.getpixel((0, 0)) == (234, 19, 83, 128)
    assert result.getpixel((1, 0)) == (234, 19, 83, 128)
    assert result.getpixel((2, 0)) == (0, 0, 0, 0)
    assert image.getpixel((1, 0)) == (0, 0, 0, 0)


def test_oracle_distributes_bone_motion_between_endpoints(visibility):
    from score_boot_oracle import attachment

    leg = SimpleNamespace(
        rest=np.array([[0, 0, 2], [0, 0, 1], [0, 0, 0], [0, -1, 0]], float),
        xyz=np.array([[0, 0, 1.5], [0, 0, 1], [0, -0.75, 0], [0, -2, 0]], float),
        weights=np.array([[1, 0, 0], [0.5, 0.5, 0], [0, 0, 1], [0, 0, 1]]),
    )
    weights = attachment(leg)
    np.testing.assert_allclose(weights.sum(1), 1)
    np.testing.assert_allclose(weights[:, 3], [0, 0, 0.75, 1])
    np.testing.assert_allclose(weights @ np.tile([5, 6], (4, 1)), np.tile([5, 6], (4, 1)))


def test_partition_of_visible_errors(visibility):
    from score_boot_oracle import compare

    target = np.array([True, True, False, False])
    pred = np.array([True, False, True, True])
    alone = np.array([True, True, True, False])
    scores = compare(pred, target, alone)
    assert scores == dict(iou=0.25, isolated_iou=0.5, hidden=1, outside=1, missed=1)
