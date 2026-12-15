from pathlib import Path

import pytest
import torch


@pytest.fixture
def wrist(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_wrist

    return train_wrist


def test_ordered_pairs_share_body_camera_design_and_arm(wrist):
    from wrist_features import paired_rows

    rows = [
        (dict(body=b, view=v, name=c, clip=arm, phase=i, landmarks=[[1, 2]] * 3 + [[i, i]]), None)
        for i in [1, 2, 0]
        for v in ("a", "b")
        for c in ("x", "y")
        for arm in ("l", "h")
        for b in ("p", "q")
    ]
    pairs = paired_rows(rows, 3)
    assert len(pairs) == 48
    for a, b in pairs:
        left, right = rows[a][0], rows[b][0]
        assert left["phase"] < right["phase"]
        for key in ("body", "view", "name", "clip"):
            assert left[key] == right[key]
    with pytest.raises(ValueError, match="phase"):
        paired_rows(rows[:-1], 3)
    rows[0][0]["landmarks"][2] = [0, 0]
    with pytest.raises(ValueError, match="Arm moved"):
        paired_rows(rows, 3)


def points(axes):
    axes = torch.tensor(axes, dtype=torch.float32)
    return torch.stack([torch.zeros_like(axes), axes], 1)


def test_relative_rotation_preserves_sign_and_ignores_translation_and_length(wrist):
    truth = points([[1, 0], [0, 2], [0, 1], [2, 0]])
    torch.testing.assert_close(wrist.rotations(truth), torch.tensor([[0.0, 1.0], [0.0, -1.0]]))
    assert wrist.relative_loss(truth * 2 + 3, truth).item() == pytest.approx(0.0)
    assert wrist.relative_loss(truth.flip(0).roll(2, 0), truth).item() == pytest.approx(2.0)


def test_relative_rotation_gradient_reaches_both_examples(wrist):
    truth = points([[1, 0], [0, 1]])
    pred = points([[1, 0], [1, 1]]).requires_grad_()
    wrist.relative_loss(pred, truth).backward()
    assert pred.grad.isfinite().all() and (pred.grad[:, 1].norm(dim=1) > 0).all()
    assert wrist.relative_loss(pred, points([[0, 0], [1, 1]])).item() == 0


def test_fixed_seed_keeps_original_draws_when_sampling_augmented_rows(wrist):
    cfg = dict(steps=5, batch=8, pairs_per_batch=2)
    data = dict(original=80, sweeps=torch.tensor([[81, 82], [91, 92]]))
    rng = torch.Generator().manual_seed(43)
    for ids, match in wrist.batches(data, cfg, 43):
        torch.testing.assert_close(ids, torch.randint(80, (8,), generator=rng))
        assert match.shape == (4,)
        assert (match[1::2] - match[::2] == 1).all()


def test_turn_error_across_angle_wrap(wrist):
    from measure_wrist import angle_error

    assert angle_error(179, -179) == 2
    assert angle_error(-179, 179) == 2
    assert angle_error(-60, 45) == 105


def test_exchange_preserves_entire_axis_and_frame_key(wrist):
    from check_wrist import cross

    records = {
        "a": {"p": {"peak": [4, 5, 0, 20], "paired-80": [2, 1, -1, 3]}},
        "b": {"p": {"peak": [1, 2, 0, 3], "paired-80": [8, 7, 5, -2]}},
    }
    assert cross(records, "a", "b")["p"] == dict(
        own=[2, 1, -1, 3], swap=[8, 7, -1, 3], peak_grip=[4, 5, -1, 3]
    )


def test_recrop_preserves_window_and_samples_finer_grid(wrist, tmp_path):
    import numpy as np
    from PIL import Image
    from wrist_features import recrop

    # Alternating columns have the same midpoint average in every low-resolution pixel.
    img = np.full((400, 400, 4), 255, dtype=np.uint8)
    img[:, ::2, :3] = 0
    Image.fromarray(img).save(tmp_path / "base.png")
    dataset = tmp_path, 400, 1.0, [({"folder": "example"}, None)]
    inputs = dict(index=torch.tensor([0]), centers=torch.tensor([[[0.5, 0.5]]]))
    low = recrop(dataset, inputs, 40)[0, 0, 0].float()
    high = recrop(dataset, inputs, 80)[0, 0, 0].float()
    assert low.std() < 1 and high.std() > 120
    assert (low.mean() - high.mean()).abs() < 1
