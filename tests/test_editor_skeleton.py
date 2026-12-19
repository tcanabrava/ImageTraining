import base64
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def editor(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import editor_skeleton
    import run_grip_editor

    return editor_skeleton, run_grip_editor


def body(size=(48, 96), x=12):
    im = Image.new("RGBA", size)
    im.paste((50, 90, 130, 255), (x, 3, x + 10, 70))
    return im


def png_url(im):
    stream = io.BytesIO()
    im.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def test_rectangular_canvas_round_trip_and_wrapped_direction_gap(editor):
    solver, _ = editor
    image = body()
    alpha, pad = solver.prepare(image)
    assert alpha.shape == (576, 576)
    assert pad.tolist() == [24, 0]
    assert alpha[120, 40 * 6] == 255 and alpha[120, 15 * 6] == 0

    def guide(x, degrees, elevation=0):
        a, b = np.radians([degrees, elevation])
        return [[x, 180, 0], [np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)],
                [-np.sin(a), np.cos(a), 0], [0, 0, 1]]

    joints = np.array([[[180, 120], [186, 150], [210, 180]]])
    poses = solver.suggestions(
        guide(216, 0), dict(guides=[guide(216, 179, 60)], wrist_information=[99]),
        dict(guides=[guide(228, -179)]), joints, image.size, pad,
    )
    pose, = poses
    assert pose["arm"] == [[6, 20], [7, 25], [11, 30]]
    assert pose["point"] == [12, 30] and not pose["outside"]
    assert pose["weak"] and pose["gripGap"] == pytest.approx(2)
    assert pose["angleGap"] == pytest.approx(2)
    assert pose["length"] == pytest.approx(0.5)
    assert pose["width"] == pytest.approx(1)


@pytest.mark.parametrize("alpha", [0, 255])
def test_reject_frames_without_foreground_or_background(editor, alpha):
    solver, _ = editor
    with pytest.raises(ValueError, match="transparent backgrounds"):
        solver.prepare(Image.new("RGBA", (16, 16), (20, 0, 150, alpha)))


def test_cache_uses_ordered_silhouettes_and_neutral_only(editor, monkeypatch):
    solver, _ = editor
    monkeypatch.setattr(solver, "available", lambda: True)
    calls = []

    def fit(neutral, frames, size, pad):
        calls.append(size)
        return [{"frame": i} for i in range(len(frames))]

    monkeypatch.setattr(solver, "fit", fit)
    fitter = solver.Skeleton()
    a, b = body(), body(x=10)
    recolored = a.copy()
    recolored.putpixel((13, 20), (0, 255, 0, 255))
    first = fitter.track(a, [a, b])
    assert fitter.track(recolored, [recolored, b]) is first
    assert fitter.track(a, [b, a]) is not first
    fitter.track(b, [b, a])
    assert len(calls) == 3


def test_skeleton_request_accepts_unmarked_frames_and_validates_neutral(editor, tmp_path):
    _, server = editor
    result = []
    observed = []

    def track(reference, frames):
        observed.append([im.tobytes() for im in [reference, *frames]])
        return [{"frame": i} for i in range(len(frames))]

    handler = SimpleNamespace(demos={}, skeleton=SimpleNamespace(track=track), send_json=result.append)
    request = server.EditorHandler.track_request
    neutral, first, last = body(), body(x=10), body(x=14)
    payload = {"frames": [png_url(first), png_url(last)]}
    with pytest.raises(ValueError, match="neutral"):
        request(handler, payload, skeleton=True)
    with pytest.raises(ValueError, match="canvas size"):
        request(handler, dict(payload, neutral=png_url(body((48, 94)))), skeleton=True)
    request(handler, dict(payload, neutral=png_url(neutral)), skeleton=True)
    assert result == [{"poses": [{"frame": 0}, {"frame": 1}]}]
    paths = [tmp_path / f"{i}.png" for i in range(3)]
    for path, im in zip(paths, [neutral, first, last], strict=True):
        im.save(path)
    handler.demos["demo"] = dict(paths=paths[1:], neutral_path=paths[0], manifest={"hasNeutral": True})
    request(handler, {"demo": "demo"}, skeleton=True)
    assert observed == [[neutral.tobytes(), first.tobytes(), last.tobytes()]] * 2
    handler.skeleton = None
    with pytest.raises(RuntimeError, match="disabled"):
        request(handler, {"demo": "demo"}, skeleton=True)
