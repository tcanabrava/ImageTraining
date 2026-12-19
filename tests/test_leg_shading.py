import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def shading(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import leg_shading

    return leg_shading


def scene():
    p = np.zeros((5, 18, 2))
    p[:, 8:16] = [[51, 41], [45, 39], [51, 60], [45, 60], [51, 80], [45, 80], [55, 82], [49, 82]]
    images = np.full((len(p), 96, 96, 4), 255, np.uint8)
    images[:, :, :48, :3] = 180
    images[:, :, 48:, :3] = 90
    return p, images


def test_shading_reverses_a_wrong_profile_and_respects_camera_side(shading):
    p, images = scene()
    fixed, changed, info = shading.shaded_legs(p, images)
    assert info["reversed"] and changed.all()
    assert info["crossing"] == pytest.approx(-90)
    np.testing.assert_array_equal(fixed[:, 8:10], p[:, 8:10])
    np.testing.assert_array_equal(fixed[:, 10:16], p[:, [11, 10, 13, 12, 15, 14]])
    p[:, 8:10, 1] = [39, 41]
    assert not shading.shaded_legs(p, images)[1].any()


def test_shading_ignores_background_flat_color_and_frontal_views(shading):
    p, images = scene()
    masked = images.copy()
    masked[:, :, :, 3] = 0
    blank = np.full_like(images, 255)
    front = p.copy()
    front[:, 8:10, 1] = 40
    for q, rgb in [(p, masked), (p, blank), (front, images)]:
        fixed, changed, _ = shading.shaded_legs(q, rgb)
        np.testing.assert_array_equal(fixed, q)
        assert not changed.any()
    with pytest.raises(ValueError):
        shading.shaded_legs(p, images[1:])


def test_separated_bones_do_not_vote_on_crossings(shading):
    p, images = scene()
    p[:, 8:16:2, 0] += 10
    scores = shading.contrast(p, images)
    assert scores["open"] < 0
    assert scores["crossing"] == 0


def test_near_priority_only_changes_overlapping_support(shading):
    p, _ = scene()
    pose = p[0]
    a = np.zeros((96, 96), np.uint8)
    a[69, 41:55] = 255
    base = shading.side_mask(a, pose)
    near = shading.visible_side(a, pose)
    np.testing.assert_array_equal(near > 0, base > 0)
    assert (near[69, 41], near[69, 54]) == (2, 1)
    assert base[69, 47] == 2 and near[69, 47] == 1
    pose[8] = pose[9]
    np.testing.assert_array_equal(shading.visible_side(a, pose), base)


def test_shaded_side_export_has_evidence_and_preserves_input(shading, tmp_path):
    from project_boot_turn import save_identity

    p, images = scene()
    frames = [Image.fromarray(row) for row in images]
    save_identity(tmp_path, p, frames, bare=images)
    info = json.loads((tmp_path / "legs.json").read_text())
    assert info["shading"]["reversed"]
    assert info["exchanged_frames"] == list(range(len(p)))
    assert len(list((tmp_path / "sides").glob("*.png"))) == len(p)
    for frame, original in zip(frames, images, strict=True):
        np.testing.assert_array_equal(frame, original)


def test_viewer_preserves_touching_labels_and_empty_rows(shading):
    import base64

    from review_leg_shading import spans

    mask = np.zeros((96, 96), np.uint8)
    mask[0, :3] = 2
    mask[0, 3:] = 1
    mask[-1, -1] = 2
    decoded = np.zeros_like(mask)
    for row, start, end in np.frombuffer(base64.b64decode(spans(mask)), np.uint8).reshape(-1, 3):
        decoded[int(row) % 96, start:end] = 1 + int(row) // 96
    np.testing.assert_array_equal(decoded, mask)
    assert spans(mask * 0) == ""


def test_explicit_occlusion_without_rgb_keeps_original_tracks(shading, tmp_path):
    from project_boot_turn import save_identity

    poses, images = scene()
    save_identity(tmp_path, poses, [Image.fromarray(row) for row in images], occlusion=True)
    labels = json.loads((tmp_path / "legs.json").read_text())
    assert labels["occlusion"] and "shading" not in labels
    np.testing.assert_array_equal(labels["xy"], poses[:, 10:16])
    pixels = np.asarray(Image.open(tmp_path / "sides" / "0000.png"))
    np.testing.assert_array_equal(pixels[..., 0] > 0, shading.visible_side(images[0, ..., 3], poses[0]) == 1)
