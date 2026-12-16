from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch


@pytest.fixture
def pc(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import palm_consensus

    return palm_consensus


def test_normalized_features_ignore_art_scale_and_body_color(pc):
    p = np.array([[30.0, 40.0, 1.0, 3.0, 1.0, -8.0], [20.0, 17.0, 5.0, 8.0, 1.0, 6.0]])
    poses = {key: p for key in pc.EXPERTS}
    scaled = p.copy()
    scaled[:, 2:4] *= 3
    a = Image.new("RGBA", (64, 64), (153, 153, 153, 255))
    b = Image.new("RGBA", (64, 64), (0, 0, 0, 255))
    _, x = pc.evidence(poses, [a, a], [4, 2], [slice(None)])
    _, y = pc.evidence({k: scaled for k in pc.EXPERTS}, [b, b], [12, 6], [slice(None)])
    torch.testing.assert_close(x, y)
    assert np.all(pc.support(a, np.array([[-10, -10], [30, 40]])) == [[0, 0, 0], [1, 1, 1]])


def test_motion_never_spans_a_cut(pc):
    values = np.zeros((6, 5, 2))
    values[3:, 0] = 12
    assert np.any(pc.motion(values, [slice(None)]))
    assert not np.any(pc.motion(values, [slice(0, 3), slice(3, 6)]))


def test_opposite_directions_and_width_signs_are_finite(pc):
    p = np.array([[[0, 1, 3, 4, 0, 6], [4, 5, -6, -8, 2, -10]]], dtype=float)
    a = pc.blend(p, np.full((1, 2, 1), 0.5))
    np.testing.assert_allclose(a, [[2, 3, 4.5, 6, 1, 8]])
    b = pc.blend(p, np.array([[[1, 0], [0, 1]]], dtype=float))
    np.testing.assert_allclose(b, [[0, 1, -6, -8, 2, -10]])


def test_wrap_around_keeps_length(pc):
    theta = np.deg2rad([179, -179])
    p = np.ones((1, 2, 6))
    p[0, :, 2:4] = np.stack([np.cos(theta), np.sin(theta)], 1)
    np.testing.assert_allclose(pc.blend(p, np.full((1, 2, 1), 0.5))[0, 2:4], [-1, 0], atol=1e-8)


def test_miss_count_precedes_iou_and_secondary_rules_are_ineligible(pc):
    from measure_consensus import choose

    scores = {m: dict(zero=2, visible=0.9) for m in pc.RULES}
    scores.update(
        arc=dict(zero=0, visible=1), joint=dict(zero=1, visible=0.2), split=dict(zero=1, visible=0.3)
    )
    assert choose(scores) == "split"


def test_reviewer_is_symmetric_within_each_family(pc):
    x = torch.randn(60, 5, 20, generator=torch.Generator().manual_seed(7))
    y = np.linspace(0.05, 0.95, 60)
    model = pc.calibrate(x, y)
    a = pc.review_scores(x, model)
    b = pc.review_scores(x[:, [0, 2, 1, 4, 3]], model)
    np.testing.assert_allclose(a, b)
    assert sum(a >= model["threshold"]) == 12


def test_projected_arc_stops_at_reversal_and_does_not_mutate_input(pc):
    t = np.arange(6) * np.arccos(0.85)
    base = np.array([[300 + 60 * np.cos(a), 200 + 60 * np.sin(a), 40, 0, 1, 8] for a in t])
    noisy = base.copy()
    noisy[4:, 0] += 10
    candidates = np.repeat(base[:, None], 5, axis=1)
    unchanged = noisy.copy()
    result = pc.continue_arc(noisy, candidates, 576, [slice(None)])
    np.testing.assert_allclose(result[4:, 0], base[4:, 0] + 2)
    np.testing.assert_allclose(result[:4], base[:4])
    np.testing.assert_allclose(noisy, unchanged)
    noisy[4:] = noisy[[2, 1]]
    np.testing.assert_allclose(pc.continue_arc(noisy, candidates, 576, [slice(None)]), noisy)
    np.testing.assert_allclose(
        pc.continue_arc(unchanged, candidates, 576, [slice(0, 4), slice(4, 6)]), unchanged
    )


def test_review_counts_shared_inputs_and_detects_one_bad_design(pc):
    from report_consensus import coverage

    rows = []
    records = {}
    for i, levels in enumerate([[0.1, 0.2], [0, 0.4], [0.01, 0.03], [0, 0]]):
        for j, value in enumerate(levels):
            key = f"body/view/pose-{i}/design-{j}"
            rows.append(dict(folder=key, fit=dict(visible=value)))
            records[key] = dict(review=i in (0, 1, 2))
    assert coverage(rows, records, "fit") == dict(
        frames=4, flagged=3, misses=2, flagged_misses=1, low=3, flagged_low=2
    )
    records[key]["review"] = True
    with pytest.raises(ValueError):
        coverage(rows, records, "fit")


def test_policy_loading_reproduces_weights_and_rejects_configuration_drift(pc):
    import json

    models = {name: pc.Trust(20, 2 if name == "split" else 1) for name in pc.LOSSES}
    policy = dict(
        selected="soft",
        config=json.loads(pc.CONFIG.read_text()),
        state={
            name: {k: v.tolist() for k, v in model.state_dict().items()} for name, model in models.items()
        },
    )
    restored = pc.restore(policy)
    x = torch.zeros(2, 5, 20)
    p = np.ones((2, 5, 6))
    for k, y in pc.predict(p, x, models).items():
        np.testing.assert_array_equal(y, pc.predict(p, x, restored)[k])
    policy["config"]["phases"] += 1
    with pytest.raises(ValueError):
        pc.restore(policy)


def test_route_uses_entire_pose_only_when_forecast_acted(pc):
    base = np.array([[10.0, 6.0, 13.0, 12.0, 0.5, 2.0]] * 3)
    arc = base.copy()
    arc[1, 1] += 3.0
    other = base + 1.0
    expected = other.copy()
    expected[1] = arc[1]
    np.testing.assert_array_equal(pc.route_poses(base.tolist(), arc, other), expected)
