from pathlib import Path

import pytest
import torch


@pytest.fixture
def joint(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_joint_grip

    return train_joint_grip


def test_patch_pixel_centers_and_order(joint):
    canvas = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8)
    centers = torch.tensor([[[0.25, 0.25], [0.75, 0.75], [0.75, 0.25]]])
    result = joint.crops(canvas, centers, 4, 0.5)
    assert result.shape == (1, 3, 1, 4, 4)
    torch.testing.assert_close(result[:, 0], canvas[:, :, :4, :4])
    torch.testing.assert_close(result[:, 1], canvas[:, :, 4:, 4:])
    torch.testing.assert_close(result[:, 2], canvas[:, :, :4, 4:])


def test_separated_modes_remain_distinct(joint):
    locations = joint.grid(40).flatten(1).T
    logits = torch.full((1, 40, 40), -100.0)
    logits[0, 5, 6] = 9
    logits[0, 5, 7] = 8
    logits[0, 35, 29] = 7
    mean = torch.tensor([[0.5, 0.5]])
    centers = joint.hypotheses(logits, locations, mean)
    torch.testing.assert_close(centers[:, 0], mean)
    assert 6.5 < centers[0, 1, 0] * 40 < 7.5
    torch.testing.assert_close(centers[0, 2], locations[35 * 40 + 29])


def test_transverse_loss_and_confidence_gradients(joint):
    target = torch.tensor([[[0.3, 0.4], [0.5, 0.4]]])
    centers = torch.tensor([[[0.3, 0.4], [0.31, 0.4], [0.7, 0.7]]])
    scores = torch.zeros(1, 3, requires_grad=True)
    truth = target[:, None].expand(-1, 3, -1, -1)
    along = joint.objective(truth + torch.tensor([0.01, 0.0]), scores, centers, target)
    shifted = (truth + torch.tensor([0.0, 0.01])).requires_grad_()
    across = joint.objective(shifted, scores, centers, target)
    assert across > along
    across.backward()
    assert scores.grad[0, 0] < 0 < scores.grad[0, 2]
    assert torch.isfinite(shifted.grad).all()
    assert shifted.grad[0, 0, :, 1].min() > 0
