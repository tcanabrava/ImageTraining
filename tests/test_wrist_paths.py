from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def paths(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import wrist_paths

    return wrist_paths


@pytest.mark.parametrize("reverse", [False, True])
def test_visible_exit_disambiguates_identical_prefix(paths, reverse):
    t = np.arange(-7, 8)
    q = np.zeros((15, 10))
    q[:, 0] = 0.1 * np.abs(t)
    true = 0.13 + 0.2 * np.sin(2 * np.pi * (np.abs(t) if reverse else -t) / 14)
    visible = np.abs(t) > 2
    q[:, 3] = np.where(visible, true, 0)
    info = 200 * visible
    original = q.copy()
    hypotheses, decision = paths.propose(q, info)
    assert decision["turn"] == 7
    assert decision["choice"] == int(reverse)
    assert decision["frames"] == [5, 6, 7, 8, 9]
    np.testing.assert_allclose(hypotheses[int(reverse)][:, 3], true, atol=1e-10)
    mixed = paths.blend(q, hypotheses, decision)
    np.testing.assert_allclose(mixed[:, 3], (q[:, 3] + true) / 2, atol=1e-10)
    np.testing.assert_equal(mixed[visible], q[visible])
    np.testing.assert_equal(mixed[:, :3], q[:, :3])
    np.testing.assert_equal(mixed[:, 4:], q[:, 4:])
    np.testing.assert_equal(q, original)


def test_no_turn_or_unobserved_exit_keeps_baseline(paths):
    t = np.arange(-7, 8)
    q = np.zeros((15, 10))
    q[:, 0] = 0.1 * t
    assert paths.propose(q, np.where(np.abs(t) > 2, 200, 0)) is None
    q[:, 0] = np.abs(q[:, 0])
    assert paths.propose(q, np.where(t < 2, 200, 0)) is None
    assert paths.propose(q, np.full(15, 100)) is None
    assert paths.propose(q[:5], np.zeros(5)) is None


@pytest.mark.parametrize("reverse", [False, True])
def test_guarded_roll_only_changes_long_interior_gaps(paths, reverse):
    from wrist_consensus import variants, regularized_path

    t = np.arange(-8, 9)
    q = np.zeros((17, 10))
    q[:, 0] = 0.1 * np.abs(t)
    q[:, 3] = 0.1 + 0.21 * np.sin(2 * np.pi * (np.abs(t) if reverse else t) / 16)
    info = np.full(17, 100)
    info[[0, 3, 4, 7, 8, 9, 12, 16]] = 0
    q[info == 0, 3] = -0.15
    original = q.copy()
    choices = paths.propose(q, info)
    poses, decision = choices
    assert decision["choice"] == int(reverse)
    result = variants(q, info, choices)
    fitted = regularized_path(q, info, decision["turn"])
    assert np.all((paths.LOW[3] <= fitted) & (fitted <= paths.HIGH[3]))
    # Weak values may affect the final mix but never the wave fit.
    changed = q.copy()
    changed[info == 0, 3] = 0.3
    np.testing.assert_array_equal(regularized_path(changed, info, decision["turn"]), fitted)
    for method, wave in (("guarded", fitted), ("cautious", poses[int(reverse)][:, 3])):
        expected = q.copy()
        weight = 0.5 if reverse else 0.25
        expected[7:10, 3] += weight * (wave[7:10] - q[7:10, 3])
        np.testing.assert_allclose(result[method], expected)
    assert result["ridge"][3, 3] != q[3, 3]
    np.testing.assert_array_equal(q, original)
    for unchanged in variants(q, info, None).values():
        np.testing.assert_array_equal(unchanged, original)


def test_reject_weak_prefix_and_suffix_even_with_good_middle_fit(paths):
    t = np.arange(-7, 8)
    q = np.zeros((15, 10))
    q[:, 0] = 0.1 * np.abs(t)
    info = np.full(15, 200)
    info[[0, 1, 7, 14]] = 0
    q[:, 3] = 0.1
    q[info == 0, 3] = 0
    options, d = paths.propose(q, info)
    assert d["frames"] == [7]
    for pose in options:
        np.testing.assert_equal(pose[[0, 1, 14]], q[[0, 1, 14]])


def test_regularized_waves_match_augmented_least_squares(paths):
    from wrist_consensus import regularized_path

    q = np.zeros((15, 10))
    t = np.arange(len(q)) - 6
    strong = abs(t) > 2
    q[:, 3] = 0.07 + 0.12 * np.sin(abs(t) * 0.52) + 0.005 * t
    y = np.r_[q[strong, 3], np.zeros(3)]
    best_cost = np.inf
    for timeline in (t, abs(t)):
        for cycles in np.linspace(0.5, 2, 61):
            phase = timeline * 2 * np.pi * cycles / 14
            x = np.column_stack((np.ones(len(t)), np.sin(phase), np.cos(phase)))
            augmented = np.vstack((x[strong], np.diag([1.5 / 12, 1.5 / 20, 1.5 / 20])))
            coef = np.linalg.lstsq(augmented, y, rcond=None)[0]
            cost = np.sum((augmented @ coef - y) ** 2)
            path = x @ coef
            if cost < best_cost and np.all((path >= paths.LOW[3]) & (path <= paths.HIGH[3])):
                best_cost, expected = cost, path
    np.testing.assert_allclose(regularized_path(q, 100 * strong, 6), expected, atol=1e-10)


def test_illegal_penalized_wave_keeps_original_path(paths, monkeypatch):
    import wrist_consensus as consensus

    q = np.zeros((15, 10))
    t = np.arange(len(q)) - 7
    q[:, 0] = 0.1 * abs(t)
    info = 100 * (abs(t) > 2)
    q[:, 3] = np.where(info, 0.1, 0.0)
    choices = paths.propose(q, info)
    monkeypatch.setattr(consensus, "HIGH", np.zeros(10))
    assert consensus.regularized_path(q, info, 7) is None
    outputs = consensus.variants(q, info, choices)
    np.testing.assert_allclose(outputs["ridge"], paths.blend(q, *choices))
    np.testing.assert_equal(outputs["guarded"], outputs["cautious"])


def test_saved_refit_preserves_original_estimates_and_checks_guides(paths, monkeypatch):
    import refine_wrist_paths as command

    class Rig:
        @staticmethod
        def guide(q):
            return q.copy()

    monkeypatch.setattr(command, "Rig", lambda *args: Rig())
    t = np.arange(-7, 8)
    q = np.zeros((15, 10))
    q[:, 0] = 0.1 * np.abs(t)
    observed = np.abs(t) > 2
    q[:, 3] = np.where(observed, 0.13 + 0.2 * np.sin(2 * np.pi * np.abs(t) / 14), 0)
    base = dict(angles=q.tolist(), guides=q.tolist(), wrist_information=(200 * observed).tolist())
    clip = dict(shape=[0.5] * 4, camera=[], estimates={"jerk": base}, input_hashes=[""] * 16)
    out = command.refine(clip, None)["estimates"]
    assert out["blend"] == out["reverse_only"]
    assert out["blend"]["angles"][7][3] == pytest.approx(0.065)
    assert out["guarded"] == out["ridge"]
    assert out["guarded"]["angles"][7][3] == pytest.approx(0.065, abs=0.005)
    assert out["guarded"]["guides"] == out["guarded"]["angles"]
    assert clip["estimates"] == {"jerk": base}
    base["guides"][7][3] = 0.51
    with pytest.raises(ValueError, match="Inconsistent"):
        command.refine(clip, None)


def test_matching_requires_identical_prefix_and_later_difference(paths):
    pytest.importorskip("torch")
    from score_wrist_paths import twins, hidden_data

    a, b = "xcontinue", "xreverse"
    clips = {
        k: dict(hashes=list(range(15)), guides={"jerk": [v] * 15, "paths": [v] * 15, "blend": [v] * 15})
        for k, v in ((a, 0), (b, 1))
    }
    assert not twins(clips)
    clips[b]["hashes"][8] = -1
    assert not twins(clips)
    clips[b]["hashes"][8] = 8
    clips[b]["hashes"][10] = -1
    pairs = twins(clips)
    assert pairs == {a: (b, 10), b: (a, 10)}
    frames = [
        dict(folder=f"{k}-{i}/axe", parts=[dict(axes=[axis])])
        for k, axis in ((a, [1, 0]), (b, [0, 1]))
        for i in range(15)
    ]
    limits = hidden_data([(frames,)], clips, pairs)
    assert len(limits) == 4
    np.testing.assert_allclose(list(limits.values()), 45)
    for k in ("jerk", "paths", "blend"):
        assert clips[a]["guides"][k] == [0] * 15
        assert clips[a]["guides"]["swapped_" + k] == [0] * 8 + [1] * 2 + [0] * 5


def test_acceleration_penalty_and_eligibility(paths):
    from wrist_consensus import regularized_path
    from wrist_dynamics import acceleration_path, estimates

    t = np.arange(-7, 8)
    q = np.zeros((15, 10))
    q[:, 0] = 0.1 * np.abs(t)
    info = 150 * (abs(t) > 2)
    q[:, 3] = np.where(info, 0.12 + 0.21 * np.sin(2 * np.pi * abs(t) / 14), 0)
    original = q.copy()
    baseline = regularized_path(q, info, 7)
    np.testing.assert_allclose(acceleration_path(q, info, 7, strength=0), baseline)
    penalized = acceleration_path(q, info, 7)
    assert np.mean(np.diff(penalized, n=2) ** 2) <= np.mean(np.diff(baseline, n=2) ** 2)
    for result in estimates(q, info).values():
        np.testing.assert_array_equal(result[info > 0], original[info > 0])
        np.testing.assert_array_equal(np.delete(result, 3, axis=1), np.delete(original, 3, axis=1))
    for result in estimates(q, np.ones(len(q)) * 200).values():
        np.testing.assert_array_equal(result, original)
    np.testing.assert_array_equal(q, original)
