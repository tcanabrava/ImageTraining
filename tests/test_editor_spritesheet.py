import io
import json
from pathlib import Path

from PIL import Image, ImageDraw
import pytest


@pytest.fixture
def editor(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_grip_editor

    return run_grip_editor


def test_headwear_sheet_preserves_native_cells_alpha_and_timing(editor):
    layout = {"width": 12, "height": 8, "frameWidth": 4, "frameHeight": 4, "firstCell": 3, "duration": 90}
    layers = [Image.new("RGBA", (4, 4), rgba) for rgba in [(60, 110, 150, 128), (12, 72, 196, 255)]]

    data, manifest = editor.sheet_export(layers, layout)

    with Image.open(io.BytesIO(data)) as atlas:
        assert atlas.mode == "RGBA" and atlas.size == (12, 8)
        assert atlas.crop((8, 0, 12, 4)).tobytes() == layers[0].tobytes()
        assert atlas.crop((0, 4, 4, 8)).tobytes() == layers[1].tobytes()
        assert atlas.crop((0, 0, 8, 4)).getbbox() is None
        assert atlas.crop((4, 4, 12, 8)).getbbox() is None
    entries = json.loads(manifest)["frames"]
    assert [entry["cell"] for entry in entries] == [3, 4]
    assert [entry["durationMs"] for entry in entries] == [90, 90]


@pytest.mark.parametrize("patch", [{"firstCell": 4}, {"frameWidth": 3}, {"duration": True}])
def test_invalid_sheet_grid_is_rejected(editor, patch):
    layout = {"width": 8, "height": 8, "frameWidth": 4, "frameHeight": 4, "firstCell": 1, "duration": 90}
    layers = [Image.new("RGBA", (4, 4))] * 2
    with pytest.raises(ValueError):
        editor.sheet_export(layers, layout | patch)


def test_headwear_suggestions_keep_mark_and_follow_rigid_motion(editor):
    frames = []
    for dx, dy in [(0, 0), (2, 1), (-2, 2)]:
        frame = Image.new("RGBA", (64, 64))
        ImageDraw.Draw(frame).rectangle((27 + dx, 9 + dy, 35 + dx, 23 + dy), fill=(200, 200, 200, 255))
        frames.append(frame)
    estimator = editor.HeadwearEstimator(Path("unused-headwear-checkpoint.pt"))
    track = estimator.track(frames, [(0, 31.5, 10.5)])
    assert [item["point"] for item in track] == [[31.5, 10.5], [33.5, 11.5], [29.5, 12.5]]
    assert not any(item["needs_review"] for item in track)
