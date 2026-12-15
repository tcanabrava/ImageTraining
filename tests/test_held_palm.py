from pathlib import Path

import pytest
import torch


@pytest.fixture
def held(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_held_palm
    import measure_held_palm

    return train_held_palm, measure_held_palm


def test_split_keeps_pose_bank_and_remaps_paired_rows(held):
    train, _ = held
    data = dict(
        original=4,
        index=torch.arange(6).repeat_interleave(2),
        ratio=torch.arange(12),
        truth=torch.arange(12) + 4,
        sweeps=torch.tensor([[4, 6], [5, 7], [8, 10], [9, 11]]),
    )
    keep = torch.tensor([False] * 2 + [True] * 2 + [False] * 4 + [True] * 4)
    sample = train.subset(data, keep)
    assert sample["original"] == 2
    assert sample["index"].tolist() == [1, 1, 4, 4, 5, 5]
    assert sample["sweeps"].tolist() == [[2, 4], [3, 5]]
    assert sample["ratio"][sample["sweeps"]].tolist() == [[8, 10], [9, 11]]
    assert sample["truth"].tolist() == [6, 7, 12, 13, 14, 15]
    keep[6] = True
    with pytest.raises(ValueError, match="wrist pair"):
        train.subset(data, keep)


def test_damping_moves_only_grip_and_ensemble_uses_vectors(held):
    _, measure = held
    first = [10, 4, -4, 1]
    second = [2, 8, -4, -1]
    assert measure.damp(first, second[:2], 0.5) == [6, 6, -4, 1]
    assert measure.average({"pose": {"held": first}}, {"pose": {"held": second}}) == {
        "pose": {"held": [6, 6, -4, 0]}
    }


def test_projected_axis_and_grip_contributions_average_both_orders(held):
    _, measure = held
    row = {
        mode: dict(visible=0.1) for mode in ("seen", "held", "mixed", "seen_half", "mixed_half", "held_half")
    }
    row.update(held_grip=dict(visible=0.4), held_axis=dict(visible=0), held=dict(visible=0.3))
    result = measure.group([row])
    assert result["grip_gain"] == pytest.approx(0.3)
    assert result["axis_gain"] == pytest.approx(-0.1)
    assert result["gain"] == pytest.approx(0.2)


def test_twist_samples_can_compare_different_methods_per_encoder(held):
    _, measure = held
    rows = []
    for phase, axis in enumerate(([1, 0], [0, 1])):
        rows.append(
            (
                dict(
                    body="body",
                    view="view",
                    name="item",
                    clip="fixed",
                    pose=f"turn-{phase}",
                    folder=str(phase),
                    landmarks=[[0, 0]] * 3,
                    parts=[dict(axes=[axis])],
                ),
                None,
            )
        )
    records = {
        "full": {"0": {"full": [0, 0, 0, 1]}, "1": {"full": [0, 0, -1, 0]}},
        "0-42": {"0": {"held": [0, 0, 1, 0]}, "1": {"held": [0, 0, 0, -1]}},
    }
    motions = {"fixed": ([0, 0, 0, -1], [0, 0, 0, 1])}
    samples = measure.twist_samples((None, 0, 0, rows), records, motions)
    assert [s["truth"] for s in samples] == [90, 90]
    assert [s["estimates"] for s in samples] == [{"full": 90}, {"held": -90}]


def test_shift_control_uses_seen_rows_and_preserves_pose_lookup(held, monkeypatch, tmp_path):
    train, _ = held
    seen = torch.tensor([True, False, True, False, True, False])
    data = dict(
        original=2,
        index=torch.arange(6),
        truth=torch.zeros(6, 2, 2),
        ratio=torch.ones(6),
        sweeps=torch.tensor([[2, 4], [3, 5]]),
        centers=torch.zeros(6, 1, 2),
        parent_sha256="hash",
    )
    marker = object()
    monkeypatch.setattr(train, "OUTPUT", tmp_path)
    monkeypatch.setattr(train, "training", lambda fold, seed, cfg, shifts: (data, ~seen, marker))

    def fit(sample, seed, side, mode, cfg, order, augment):
        assert sample["index"].tolist() == [0, 2, 4]
        assert sample["sweeps"].tolist() == [[1, 2]]
        assert augment is marker
        return torch.nn.Identity()

    monkeypatch.setattr(train, "optimize", fit)
    train.fit(0, 42, True)
    state = torch.load(tmp_path / "0-42-shift.pt", weights_only=True)
    assert state["stats"]["original"] == 1
    assert state["mode"] == "shift"
