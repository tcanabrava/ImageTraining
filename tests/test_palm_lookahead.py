from pathlib import Path

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def look(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import palm_lookahead

    return palm_lookahead


def test_fusion_separates_grip_angle_and_stretch_across_wrap(look):
    def pose(x, y, angle, length):
        theta = np.deg2rad(angle)
        return np.array([[x, y, length * np.cos(theta), length * np.sin(theta), 2, 3]])

    f, b = pose(1, 2, -179, 8), pose(3, 4, 179, 2)
    result = look.blend(f, b, np.array([[1, 0.5, 0.5]]))
    np.testing.assert_allclose(result, [[1, 2, -4, 0, 2, 3]], atol=1e-12)
    np.testing.assert_allclose(look.blend(f, b, np.array([[0, 1, 0]])), pose(3, 4, -179, 2))
    with pytest.raises(ValueError):
        look.blend(f, pose(1, 2, 0, 0), np.ones((1, 3)))


def test_swapping_playback_swaps_learned_weights_and_preserves_pose(look):
    import train_palm_lookahead as training

    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, 2, 8))
    f, b = rng.normal(size=(2, 12, 6))
    net = training.fit(x, np.stack([f[:, :4], b[:, :4]], axis=1), f[:, :4], steps=3)
    p, w = look.predict(net, f, b, x)
    reverse, rw = look.predict(net, b[::-1], f[::-1], x[::-1, ::-1].copy())
    np.testing.assert_allclose(p, reverse[::-1], atol=1e-6)
    np.testing.assert_allclose(w + rw[::-1], 1, atol=1e-6)


def test_directional_passes_exchange_when_playback_reverses(look, monkeypatch):
    def estimate(direct, images, risk, grip, axis, models):
        out = direct.copy()
        out[1:, :2] += np.diff(direct[:, :2], axis=0) * 0.2
        return out, np.arange(len(out)) > 0

    monkeypatch.setattr(look, "directional", estimate)
    poses = np.array([[x, 22.0, 2.0, 3.0, 1.0, 0.0] for x in (11, 15, 20, 22, 25)])
    images = [Image.new("RGBA", (40, 40), (70, 70, 70, i * 40)) for i in range(len(poses))]
    risk = np.arange(len(poses)) * 0.2
    for n in (1, 2, 5):
        a, b, x, flags = look.candidates(poses[:n], images[:n], risk[:n], None, None, None)
        ra, rb, rx, rf = look.candidates(poses[:n][::-1], images[:n][::-1], risk[:n][::-1], None, None, None)
        np.testing.assert_allclose(a, rb[::-1])
        np.testing.assert_allclose(b, ra[::-1])
        np.testing.assert_allclose(x, rx[::-1, ::-1])
        np.testing.assert_array_equal(flags, rf[::-1])


def test_experiment_cuts_before_first_distinguishing_pixel(look):
    from measure_lookahead import cuts, reveal

    left = [Image.new("RGBA", (4, 4), (40, 40, 40, 255)) for _ in range(13)]
    right = [Image.new("RGBA", (4, 4), (80, 80, 80, 255)) for _ in range(13)]
    assert reveal(left, right) is None
    right[9].putpixel((3, 3), (80, 80, 80, 254))
    clips = [slice(0, 13), slice(13, 26)]
    assert list(cuts(left + right, clips, ["crossaa", "crossab"])) == [(*clips, 9)]
    right[7].putpixel((3, 3), (80, 80, 80, 254))
    assert not list(cuts(left + right, clips, ["crossaa", "crossab"]))
    right[6].putpixel((3, 3), (80, 80, 80, 254))
    with pytest.raises(ValueError):
        reveal(left, right)


def test_only_wrist_branches_after_shared_entry(look):
    cfg = look.read(look.CONFIG)
    for name in cfg["motions"]:
        twin = name[:-1] + ("a" if name.endswith("b") else "b")
        for field in ("motions", "timing", "controls"):
            assert cfg[field].get(name) == cfg[field].get(twin)
        a, b = cfg["wrist"][name], cfg["wrist"][twin]
        assert len(a) == len(b) == cfg["phases"] == 13
        assert a[:7] == b[:7] and a[6] == 0
        np.testing.assert_allclose(a[7:], -np.array(b[7:]))
        assert (a[5] * a[7] > 0) == (name[-1] == name[-2])


def test_component_swaps_keep_unselected_parameters_fixed(look):
    from probe_palm_lookahead import swaps

    poses = {
        "cut": [1, 2, 0, 3, 9, 10],
        "lookahead": [5, 6, 8, 0, 11, 12],
        "paired": [7, 8, 0, 3, 9, 10],
        "equal": [4, 5, 0, 3, 9, 10],
    }
    options = swaps(poses)
    assert options["angle_only"] == [1, 2, 3, 0, 9, 10]
    assert options["grip_only"] == [5, 6, 0, 3, 9, 10]
    assert options["keep_grip"] == [1, 2, 8, 0, 11, 12]
    assert options["forward_grip"] == [7, 8, 8, 0, 11, 12]
    assert options["equal_grip"] == [4, 5, 8, 0, 11, 12]
