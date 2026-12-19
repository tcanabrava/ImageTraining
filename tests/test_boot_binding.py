from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import score_boot_binding

    return score_boot_binding


@pytest.mark.parametrize("design", ["block", "point", "flare", "armor"])
def test_same_vertices_normalized_weights_on_their_own_leg(study, design):
    from loft_boots import binding, pair

    joints = {}
    for side, sign in zip("LR", (1, -1)):
        joints["foot." + side] = [sign * 0.18, -0.02, 0.07]
        joints["lowerleg01." + side] = [sign * 0.14, -0.03, 0.47]
    vertices, _, groups = pair(design, joints)
    mixed = []
    for mode in study.MODES:
        weights = np.zeros((len(vertices), 2))
        for bone, indices, w in binding(vertices, joints, groups, mode):
            assert all((vertices[i][0] > 0) == bone.endswith("L") for i in indices)
            assert 0 < w <= 1
            weights[indices, int(bone.startswith("foot"))] += w
        np.testing.assert_allclose(weights.sum(1), 1)
        mixed.append(np.sum(weights.min(1) > 0))
        if mode == "rigid":
            for bone, indices in groups.items():
                assert (weights[indices, int(bone.startswith("foot"))] == 1).all()
    assert mixed[0] == 0 < mixed[1] < mixed[2]


def test_flex_band_preserves_extremes_and_midpoint(study):
    from loft_boots import shin_weight

    for width in study.FLEX.values():
        np.testing.assert_allclose(
            shin_weight(np.array([0, 0, 0, -0.28]), np.array([-0.12, 0.02, 0.22, 0.07]), width),
            [0, 0.5, 1, 0],
        )


def test_flex_only_changes_posed_solids(study):
    from types import SimpleNamespace
    from boot_solids import cover

    rest = [SimpleNamespace(rest=np.array([[0, 0, 1], [0, 0, 0.4], [0, 0, 0]]))]
    p = np.array([0.21, 0.075, 0.07, 0.085, 0, 0.2, 0.08, 0, 0, 4])

    def points(foot, width):
        return cover(
            rest,
            ([], [(np.zeros(3), np.eye(3), foot)]),
            p,
            lambda chunks: np.concatenate([x for x, _, _ in chunks]),
            flex_width=width,
        )

    reference = points(np.eye(3), None)
    turned = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    for width in study.FLEX.values():
        np.testing.assert_array_equal(points(np.eye(3), width), reference)
        assert not np.allclose(points(turned, width), points(turned, None))


def test_pair_and_ankle_scores_separate_visibility_from_wrong_side(study):
    actual = np.array([[[1, 2, 0], [1, 0, 0]]])
    guess = np.array([[[2, 2, 1], [0, 0, 0]], actual[0]])
    region = np.array([[True, True, False], [False, False, False]])
    values = study.scores(actual, guess, region)
    np.testing.assert_allclose(values, [[[0.5, 1, 0.2, 1, 1], [1, 1, 1, 0, 0]]])


def test_calibration_selects_by_disagreement_and_excludes_reference(study):
    pair = np.array([np.eye(3) * 0.6, np.eye(3), np.eye(3) * 0.8])
    pair[1, 2] = [1, 0, 0]
    result = study.extra_frame(pair, [2, 7, 0])
    np.testing.assert_allclose(
        result, [[0.7, 0, 0.7, 0.7, 0.7], [0, 0, 0.7, 0.7, 0.7], [0, 0.7, 0.7, 0, 0.7]]
    )


def test_pitch_retries_only_clipped_feet_and_ties_keep_original(study, monkeypatch):
    def draw(leg, delta, options, start, factor):
        silhouettes = np.zeros((len(options), 1, 2))
        silhouettes[:, 0, leg] = abs(options[:, 2]) / 50
        return silhouettes

    monkeypatch.setattr(study, "leg_masks", draw)
    angles = np.array([[1.0, 2.0, 25.0, 3.0], [4.0, 5.0, -21.0, 6.0]])
    original = angles.copy()
    result = study.extend_pitch([0, 1], 0, angles, np.array([[0.9, 1.0]]))
    np.testing.assert_array_equal(result[:, 2], [45, -21])
    np.testing.assert_array_equal(angles, original)
    angles[1, 2] = -25
    result = study.extend_pitch([0, 1], 0, angles, np.array([[0.6, 0.8]]))
    np.testing.assert_array_equal(result[:, 2], [30, -40])
    monkeypatch.setattr(study, "leg_masks", lambda l, d, a, s, f: np.zeros((len(a), 1, 2)))
    np.testing.assert_array_equal(study.extend_pitch([0, 1], 0, angles, np.ones((1, 2))), angles)


def test_matching_compares_same_shape_even_if_selector_picks_shell(study):
    scores = np.zeros((2, 3, len(study.METHODS), 5))
    scores[:, :, :3, 0] = np.eye(3)
    scores[:, :, study.METHODS.index("selected"), 0] = 0.2
    case = dict(
        case="walk/body/view/boot",
        scores=scores,
        changes=scores[:, :, :3],
        solid=False,
        neutral_max=0,
        neutral_pixels=0,
        stable=np.zeros((2, 2)),
        disagreement=[2, 1],
        pitch_scores=np.tile(scores[:, :, [0], 0], (1, 1, 3)),
        pitch_error=np.zeros((2, 2, 2)),
        pitch_changed=0,
        review=[dict(frame="test")] * 2,
    )
    result = study.summarize([case], True)
    assert result["matched_change"]["mean"] == pytest.approx(2 / 3)
    assert result["selected"]["pair"] == pytest.approx(0.2)
    assert result["best_common_per_clip"] == pytest.approx(1 / 3)
    assert result["best_separate_per_clip"] == 1
