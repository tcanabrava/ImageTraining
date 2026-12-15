from pathlib import Path

import pytest
import torch


@pytest.fixture
def visual(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_visual_selector

    return train_visual_selector


def test_body_folds_cover_each_sample_once(visual):
    from crossfit_attachments import partition

    pairs = [({"body": b}, None) for b in ["a", "b", "c", "a", "d"]]
    groups = [["a", "c"], ["b", "d"]]
    assert partition(pairs, groups, 0) == [1, 4]
    assert partition(pairs, groups, 1) == [0, 2, 3]
    for invalid in [[["a", "b"], ["b", "c", "d"]], [["a"], ["b", "c"]]]:
        with pytest.raises(ValueError):
            partition(pairs, invalid, 0)


def test_other_candidates_cannot_change_a_score(visual):
    model = visual.Selector().eval()
    x = torch.randint(0, 256, (2, 7, 48, 48), dtype=torch.uint8)
    with torch.no_grad():
        scores = model(x)
        changed = x.clone()
        changed[:, 3:] = 0
        torch.testing.assert_close(scores[:, 0], model(changed)[:, 0])
        torch.testing.assert_close(scores.flip(1), model(torch.cat([x[:, :2], x[:, 2:].flip(1)], dim=1)))


def test_selector_respects_the_three_candidate_budget(visual):
    values = torch.tensor([[0.7, 0.6, 0.9, 0.1, 0.2], [0.2, 0.7, 0.6, 0.8, 0.1]])
    assert visual.decisions(values, (1, 0, 2), 0.0).tolist() == [2, 0]
    assert visual.decisions(values, (1, 3, 4), 0.0).tolist() == [0, 1]
    assert visual.decisions(values, (1, 0, 2), 1.0).tolist() == [0, 0]


def test_common_window_keeps_offscreen_padding(visual):
    from render_selector_inputs import window

    assert window([10, 4], 100, 0.32) == (-6, -12, 26, 20)


def test_mismatched_crops_never_cross_a_view_or_predictor(visual):
    from check_visual_selector import other_poses

    rows = [
        dict(folder=f"body/{view}/{pose}/gear", pose=pose, seed=seed)
        for pose in ("a", "b", "c")
        for seed in (42, 43)
        for view in ("front", "quarter")
    ]
    assert other_poses(rows, 0) == list(range(len(rows)))
    order = other_poses(rows, 1)
    assert sorted(order) == list(range(len(rows)))
    for row, i in zip(rows, order, strict=True):
        assert row["pose"] != rows[i]["pose"]
        assert row["seed"] == rows[i]["seed"]
        assert row["folder"].split("/")[1] == rows[i]["folder"].split("/")[1]


def test_validation_policy_can_reject_every_switch(visual):
    predicted = torch.tensor([[0.7, 0.6, 0.9, 0.8, 0.1]])
    truth = torch.tensor([[0.1, 0.6, 0.3, 0.2, 0.1]])
    _, trials = visual.select_policy(predicted, truth)
    for result in trials.values():
        assert result["selected"]["changes"] == 0
    truth[0, 3] = 0.9
    name, trials = visual.select_policy(predicted, truth)
    assert name == "orientation"
    assert trials[name]["selected"]["changes"] == 1
