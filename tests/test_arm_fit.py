from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch


@pytest.fixture
def arm(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import arm_fit

    return arm_fit


def test_forearm_scale_is_learned_in_normalized_coordinates(arm):
    joints = np.array([[[5, 1], [0, 2], [0, 1], [4, 1]], [[2, 11], [1, 1], [2, 1], [2, 9]]], dtype=float)
    ratio = arm.forearm_ratio(torch.from_numpy(joints / 100))
    assert ratio == pytest.approx(0.25)
    np.testing.assert_allclose(arm.extended(joints * 5, ratio), joints[:, 0] * 5)


def test_depth_uses_alpha_pixel_centers_and_canvas_border(arm):
    im = Image.new("RGBA", (100, 100), (0, 0, 0, 255))
    assert arm.interior(im, (50.5, 50.5))
    assert not arm.interior(im, (1.5, 50.5))
    im.putpixel((52, 50), (255, 255, 255, 127))
    assert not arm.interior(im, (50.5, 50.5))
    im.putpixel((52, 50), (0, 0, 0, 128))
    assert arm.interior(im, (50.5, 50.5))


def test_fallback_depends_only_on_original_prediction(arm):
    im = Image.new("RGBA", (100, 100), (0, 0, 0, 255))
    poses = {
        "track": [[50, 50, 3, 4, 0, 8], [1, 50, 5, 6, 0, 7]],
        "global": [[10] * 6] * 2,
        "refined": [[20] * 6] * 2,
    }
    points = np.zeros((2, 4, 2))
    points[:, 0] = [[0, 0], [50, 50]]
    gate = arm.alternatives([im, im], points, np.ones((2, 2)), 0.3, poses)
    assert gate.tolist() == [True, False]
    assert poses["fallback_arm_point"] == [[0, 0, 3, 4, 0, 8], poses["track"][1]]
    assert poses["hybrid"] == [[10] * 6, [20] * 6]
    assert poses["track"][0][:2] == [50, 50]


def test_clips_have_independent_temporal_boundaries(arm):
    points = np.zeros((2, 4, 2))
    points[1, 2:] = [80, -40]
    rotations = np.broadcast_to(np.eye(3), (2, 4, 3, 3))
    xy, _ = arm.combine(points, rotations, 576, [slice(0, 2), slice(2, 4)])
    np.testing.assert_allclose(xy, points.mean(0))
    assert not np.allclose(xy, arm.combine(points, rotations, 576, [slice(0, 4)])[0])


def test_grip_control_ignores_auxiliary_labels(arm):
    from train_arm import objective

    images = torch.zeros(2, 2, 128, 128, dtype=torch.uint8)
    points = torch.full((2, 4, 2), 0.5)
    axes = torch.eye(3).repeat(2, 1, 1)
    model = arm.Arm()
    changed = points.clone()
    changed[:, 1:] = 0.1
    with torch.no_grad():
        for anatomy in (True, False):
            a = objective(model, images, points, axes, anatomy)
            b = objective(model, images, changed, axes, anatomy)
            assert torch.isfinite(a) and torch.isfinite(b)
            assert (a.item() != b.item()) == anatomy


def test_counterfactual_preserves_length_and_shape(arm):
    from measure_arm import diagnostic_poses, DIAGNOSTICS

    part = dict(origin=[1, 2, 3], axes=[[0, -40, 42]])
    base = [50, 60, 3, 4, 0.2, -2.5]
    d = diagnostic_poses(base, part, np.array([[0, 0], [1, 1], [1, 5]]), 0.25)
    assert tuple(d) == DIAGNOSTICS
    assert d["true_joints"] == [1, 6, *base[2:]]
    assert d["true_grip"] == [1, 2, *base[2:]]
    assert d["true_direction"] == [50, 60, 0, -5, 0.2, -2.5]
    assert d["true_both"] == [1, 2, 0, -5, 0.2, -2.5]


def test_paired_design_expansion_uses_only_neutral_marks(arm):
    from measure_temporal_palm import scale_marks

    poses = {"track": [6, 8, 9, 12, 0.1, -2]}
    part = dict(origin=[12, 15], axes=[[10, 20]])
    assert scale_marks(part, np.array([5, 10]), [12, 15], poses)["track"] == [6, 8, 18, 24, 0.1, -2]
    with pytest.raises(ValueError):
        scale_marks(part, np.array([5, 10]), [10, 15], poses)


def test_identical_input_angle_bound_weights_each_example_and_wraps(arm):
    from arm_data import collisions

    theta = torch.deg2rad(torch.tensor([179.0, -179.0, 30.0, 0.0, 90.0, 21.0]))
    axes = torch.stack([theta.cos(), theta.sin()], 1)[:, None]
    data = {"axes": axes, "deep": torch.tensor([True, False, True, True, False, True])}
    result = collisions([[0, 1], [2, 3, 4], [5]], data)
    assert result["groups"] == 2 and result["frames"] == 5 and result["interior"] == 3
    assert result["min_mae_deg"] == pytest.approx((2 + 90) / 5, abs=1e-5)
    assert result["max_gap_deg"] == pytest.approx(90)


def test_selection_cannot_choose_oracle_or_silently_change_winner(arm, monkeypatch, tmp_path):
    import measure_arm as measure

    monkeypatch.setattr(measure, "OUTPUT", tmp_path)
    dest = tmp_path / "development"
    path = dest / "predictions.json"
    frozen = dict(
        config=measure.joint.read(measure.CONFIG),
        hashes={},
        ratio=0.25,
        records={"one": dict(poses={"track": [], "extension": []})},
    )
    measure.save_json(path, frozen)
    scores = {name: dict(visible=v) for name, v in {"track": 0.3, "extension": 0.4, "true_both": 0.9}.items()}
    report = dict(prediction_sha256=measure.digest(path), overall=dict(scores=scores))
    measure.save_json(dest / "comparison.json", report)
    policy = measure.select()
    assert policy["selected"] == "extension"
    assert "true_both" not in policy["scores"]
    scores["track"]["visible"] = 0.5
    measure.save_json(dest / "comparison.json", report)
    with pytest.raises(ValueError, match="already frozen"):
        measure.select()
    frozen["ratio"] = 0.45
    measure.save_json(path, frozen)
    with pytest.raises(ValueError, match="Stale development"):
        measure.select()


def test_deployed_rule_uses_prior_for_edge_and_tracks_entire_clip(arm, monkeypatch, tmp_path):
    import json

    config = arm.joint.read(arm.CONFIG)
    policy = dict(selected="fallback_global", hashes={}, config=config)
    monkeypatch.setattr(arm, "OUTPUT", tmp_path)
    (tmp_path / "selection.json").write_text(json.dumps(policy))
    image = tmp_path / "body.png"
    Image.new("RGBA", (100, 100), (153, 153, 153, 255)).save(image)

    def predict(inputs, seed, mode, size, hashes):
        assert len(inputs) == 2 and mode == "arm"
        points = np.full((2, 4, 2), 30.0 + 2 * (seed - 42))
        return points, None, np.tile(np.eye(3), (2, 1, 1))

    monkeypatch.setattr(arm, "full_body", predict)
    poses = [[1, 1, 4, 5, 0, 9], [50, 50, 5, 3, 1, 2]]
    prior = np.zeros((2, 2, 2))
    refs = np.tile(np.eye(3), (2, 1, 1))
    result, points, gate = arm.interior_fit(image, [image, image], poses, prior, refs, [10, 0], {})
    assert gate == [False, True]
    assert result[0] == poses[0]
    np.testing.assert_allclose(result[1], [31, 31, 10, 0, 0, 10])
    np.testing.assert_allclose(points[:, 0], prior[:, 0])
    np.testing.assert_allclose(points[:, 1], [[30, 30], [32, 32]])


def test_control_reuses_same_switch(arm):
    from measure_arm import matched_control

    def metrics(v):
        return dict(visible=v)

    rows = [
        dict(
            body="b",
            view="v",
            pose=str(i),
            motion="m",
            interior=True,
            gate=bool(i),
            track=metrics(0.1),
            **{"global": metrics(0.4)},
            global_control=metrics(0.6),
            fallback_global=metrics(0.4 if i else 0.1),
        )
        for i in range(2)
    ]
    result = matched_control(rows)
    assert result["overall"]["fallback_global_control"]["visible"] == pytest.approx(0.35)
    assert result["overall"]["fallback_global"]["visible"] == pytest.approx(0.25)
