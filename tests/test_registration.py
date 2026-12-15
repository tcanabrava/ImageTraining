import pytest

from equipment_fitter.registration import rotation_plateaus


@pytest.mark.parametrize("a", (-90, 90, 0, -180))
def test_plateau_wraps_and_is_independent_of_order(a):
    poses = [(0, -9, a + i) for i in (0, 2, 1, -2, -1, 0)]
    peaks = rotation_plateaus(poses)
    assert peaks == rotation_plateaus(reversed(poses))
    assert len(peaks) == 1
    assert peaks[0]["pose"] == [0, -9, a]
    assert peaks[0]["count"] == 5


def test_disconnected_modes_and_translations_survive():
    poses = [(0, 0, 90), (1, 0, 89), (0, 0, 89), (0, 0, -90)]
    peaks = rotation_plateaus(poses)
    assert [p["pose"] for p in peaks] == [[0, 0, 89], [0, 0, -90], [1, 0, 89]]
    assert sum(p["count"] for p in peaks) == len(poses)


def test_symmetry_and_empty_set():
    assert rotation_plateaus((1, 2, a) for a in range(360)) == [
        {"pose": [1, 2, 0], "count": 360, "start": -180}
    ]
    with pytest.raises(ValueError):
        rotation_plateaus([])


def test_donor_search_replays_the_selected_render(monkeypatch):
    from pathlib import Path
    from PIL import Image, ImageDraw

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from donor_registration import register
    from equipment_fitter.rigid_motion import pose_layer

    ref = Image.new("RGBA", (96, 96))
    draw = ImageDraw.Draw(ref)
    draw.rectangle((48, 47, 58, 49), fill="white")
    draw.rectangle((55, 46, 57, 52), fill="white")
    grip = (48.5, 48.5)
    target = pose_layer(ref, grip, (2, -3, 90))
    fit = register(ref, target, grip)
    assert fit["iou"] == 1
    assert fit["ties"] > 1
    assert fit["ties"] == sum(p["count"] for p in fit["peaks"])
    assert fit["pose"] == [2, -3, 90]
    for peak in fit["peaks"]:
        assert pose_layer(ref, grip, peak["pose"]).tobytes() == target.tobytes()
