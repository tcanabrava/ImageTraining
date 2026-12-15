from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def banks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import measure_orientation_banks

    return measure_orientation_banks


def test_equal_budget_and_fixed_grip(banks):
    locations = [[25, 30, 2, 3], [40, 80, 20, 0], [30, 10, 4, 5]]
    poses = banks.candidates(locations, 15)
    assert [poses[i] for i in banks.BANKS["location"]] == [locations[1], locations[0], locations[2]]
    rotated = np.array([poses[i] for i in banks.BANKS["orientation"]])
    np.testing.assert_array_equal(rotated[:, :2], [[40, 80]] * 3)
    np.testing.assert_allclose(np.linalg.norm(rotated[:, 2:], axis=1), 20)
    np.testing.assert_allclose(np.degrees(np.arctan2(rotated[:, 3], rotated[:, 2])), [0, 15, -15])


def test_two_phases_in_each_rendered_clip(banks):
    rows = [
        (dict(body="train-01", view="view-2", clip="clip-1", pose=f"clip-1-{i:02}"), None) for i in range(8)
    ]
    rows.append((dict(clip="geometry"), None))
    assert banks.training_indices(rows, 4) == [0, 4]


def test_margin_uses_central_pose_by_default(banks):
    from train_orientation_selector import choose

    gains = torch.tensor([[0.05, 0.02], [0.07, 0.06], [0.08, 0.10], [-0.3, -0.5]])
    assert choose(gains, 0.05).tolist() == [0, 1, 2, 0]


def test_score_summary_distinguishes_coverage_from_selection(banks):
    from train_orientation_selector import summarize

    rows = [
        dict(
            central=0.2,
            location=dict(best=0.9, visible=0.1, index=2),
            orientation=dict(best=0.2, visible=0.2, index=0),
        ),
        dict(
            central=0.0,
            location=dict(best=0.0, visible=0.0, index=0),
            orientation=dict(best=0.4, visible=0.4, index=1),
        ),
    ]
    report = summarize(rows)
    assert report["location"]["best"] == 0.45
    assert report["location"]["visible"] == 0.05
    assert report["location"]["worse"] == 1
    assert report["location"]["all_zero"] == 1
    assert report["orientation"]["opportunities"] == report["orientation"]["improved"] == 1
