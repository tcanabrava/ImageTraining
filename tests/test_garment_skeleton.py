from pathlib import Path
import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def garment(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import garment_skeleton

    return garment_skeleton


def test_skin_motion_and_identity(garment):
    q = np.random.default_rng(42).uniform(3, 25, (18, 2))
    tile = np.zeros((32, 32))
    tile[7:9, 10:21] = 1
    for category in garment.PARTS:
        weights = garment.skin(np.array([[0, 1], [9, 9]]), q, 32, category)
        np.testing.assert_allclose(weights.sum(1), 1)
        np.testing.assert_array_equal(tile, garment.warp(tile, q, q, category))
        moved = garment.warp(tile, q, q + [3, -2], category)
        np.testing.assert_allclose(moved, np.roll(tile, (-2, 3), axis=(0, 1)), atol=1e-12)
    np.testing.assert_array_equal(garment.fit(tile, tile, q), q)
    with pytest.raises(ValueError, match="Empty"):
        garment.fit(tile, tile * 0, q)


def test_helmet_uses_color_and_preserves_rgba(garment):
    from project_garment import project

    body = np.zeros((48, 48, 4), dtype=np.uint8)
    body[10:42, 18:28] = [12, 34, 56, 255]
    body[11:16, 20:24] = [255, 140, 100, 255]
    shifted = np.roll(body, (2, -1), axis=(0, 1))
    gear = np.zeros_like(body)
    gear[9:15, 17:29] = [245, 12, 78, 180]
    result = project(*map(Image.fromarray, (body, shifted, gear)), "helmet")
    np.testing.assert_array_equal(result, np.roll(gear, (2, -1), axis=(0, 1)))
    with pytest.raises(ValueError, match="joints"):
        project(*map(Image.fromarray, (body, shifted, gear)), "boots")


def test_timeline_repeated_cels_and_mismatch(garment):
    from score_helmet_styles import timed_frames

    tiles = [(0, 75, "a"), (1, 75, "b"), (2, 75, "c")]
    assert list(timed_frames(tiles, [(0, 150, "x"), (1, 75, "y")])) == [("a", "x"), ("b", "x"), ("c", "y")]
    with pytest.raises(ValueError):
        list(timed_frames(tiles, [(0, 100, "x"), (1, 125, "y")]))


def test_synthetic_joint_shift_moves_toward_target(garment):
    source = np.zeros((64, 64))
    source[5:58, 24:38] = 1
    target = np.roll(source, (1, 2), axis=(0, 1))
    q = np.column_stack([np.full(18, 31.0), np.linspace(6, 56, 18)])
    estimate = garment.fit(source, target, q)
    assert np.mean(np.linalg.norm(estimate - (q + [2, 1]), axis=1)) < 1.5
