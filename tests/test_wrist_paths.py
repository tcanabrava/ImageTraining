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
