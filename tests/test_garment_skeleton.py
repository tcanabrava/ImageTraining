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


def test_boot_warp_keeps_legs_independent_and_does_not_mix_colors(garment):
    from boot_fit import split_warp

    q = np.zeros((18, 2))
    q[10:16] = [[8, 8], [24, 8], [8, 21], [24, 21], [6, 24], [22, 24]]
    art = np.zeros((32, 32, 4))
    art[20:24, 6:10] = [1, 0, 0, 1]
    art[20:24, 22:26] = [0, 0.75, 0, 0.75]
    np.testing.assert_array_equal(split_warp(art, q, q), art)
    moved = q.copy()
    moved[10:16:2] += [4, -5]
    expected = art.copy()
    expected[20:24, 6:10] = 0
    expected[15:19, 10:14] = [1, 0, 0, 1]
    np.testing.assert_allclose(split_warp(art, q, moved), expected)
    moved[10:16:2] = q[10:16:2] + [16, 0]
    both = split_warp(art, q, moved)
    np.testing.assert_array_equal(both[21, 23], [1, 0, 0, 1])
    np.testing.assert_array_equal(both[..., 3], split_warp(art[..., 3], q, moved))


def test_boot_correction_joint_order_and_camera(garment):
    import boot_fit

    source = np.zeros((96, 96))
    source[40:80, 16:25] = 1
    q = np.zeros((18, 2))
    q[10:16] = [[20, 40], [70, 40], [20, 75], [70, 75], [17, 80], [67, 80]]
    x = np.stack([boot_fit.features(source, source, q, q, i) for i in (0, 1)])
    corrections = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    model = (x, np.linalg.solve(boot_fit._kernel(x, x), corrections))
    original = q.copy()
    result = boot_fit.canonical_correct(source, source, q, q, model)
    expected = q.copy()
    expected[10:14] += [[1, 2], [5, 6], [3, 4], [7, 8]]
    np.testing.assert_allclose(result, expected)
    mirrored = lambda j: j * [-1, 1] + [96, 0]
    reflection = boot_fit.canonical_correct(source[:, ::-1], source[:, ::-1], mirrored(q), mirrored(q), model)
    np.testing.assert_allclose(reflection, mirrored(expected))
    np.testing.assert_array_equal(q, original)
    with pytest.raises(ValueError, match="96"):
        boot_fit.correct(source[:80], source, q, q, model)


def test_boot_crossing_and_toe_association(garment):
    from boot_crossing import ambiguous, reassign

    q = np.zeros((18, 2))
    q[12:16] = [[40, 70], [56, 70], [36, 74], [52, 74]]
    for sign in (-1, 1):
        ref = q * [sign, 1]
        near = ref.copy()
        near[12, 0] += 12 * sign
        assert ambiguous(ref, ref, near)
        near[12, 0] -= sign
        assert not ambiguous(ref, near, ref)
        crossed = ref.copy()
        crossed[12:14] = ref[12:14][::-1]
        assert ambiguous(ref, crossed, ref)
        np.testing.assert_array_equal(reassign(ref, crossed)[14:16], ref[14:16][::-1])
        np.testing.assert_array_equal(reassign(ref, near), near)
        np.testing.assert_array_equal(crossed[14:16], ref[14:16])


def test_boot_routing_uses_one_whole_layer(garment, monkeypatch):
    import boot_fit
    from project_garment import project

    body = Image.new("RGBA", (96, 96))
    body.paste("white", (30, 10, 65, 85))
    art = Image.new("RGBA", body.size, "blue")
    net = Image.new("RGBA", body.size, "red")
    with pytest.raises(ValueError, match="learned"):
        project(body, body, art, "boots", boot_fit="route")
    with pytest.raises(ValueError, match="boots only"):
        project(body, body, art, "pants", boot_fit="route", learned=net)

    q = np.zeros((16, 2))
    q[12:14] = [[0.4, 0.8], [0.6, 0.8]]
    joints = dict(zip(garment.LANDMARKS, q, strict=True))
    monkeypatch.setattr(boot_fit, "calibrate", lambda: None)
    monkeypatch.setattr(boot_fit, "correct", lambda x, y, ref, p, model: ref.copy())

    def route():
        return project(body, body, art, "boots", joints=joints, boot_fit="route", learned=net)

    np.testing.assert_array_equal(route(), art)
    monkeypatch.setattr(boot_fit, "canonical_correct", lambda x, y, ref, p, model: ref * [0, 1])
    np.testing.assert_array_equal(route(), net)
