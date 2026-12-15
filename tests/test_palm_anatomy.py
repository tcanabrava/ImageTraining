import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def anatomy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_palm_anatomy

    return train_palm_anatomy


def test_landmarks_join_by_character_frame_and_reject_bad_reprojection(anatomy, monkeypatch, tmp_path):
    monkeypatch.setattr(anatomy, "OUTPUT", tmp_path)
    cfg = {"landmarks": ["wrist"]}
    profile = dict(size=32, **cfg, max_error_px=0, records={"a/front/1": [[16, 24]], "a/front/0": [[0, 8]]})
    path = tmp_path / "a.json"
    path.write_text(json.dumps(profile))
    names = ["a/front/0/x", "a/front/1/y", "a/front/0/y"]
    marks = anatomy.labels(cfg, names, 32)
    torch.testing.assert_close(marks, torch.tensor([[[0.0, 0.25]], [[0.5, 0.75]], [[0.0, 0.25]]]))
    with pytest.raises(ValueError):
        anatomy.labels(cfg, names[:1], 32)
    path.write_text(json.dumps(dict(profile, max_error_px=0.5)))
    with pytest.raises(ValueError):
        anatomy.labels(cfg, names, 32)


def test_same_initial_placement_and_auxiliary_gradients(anatomy):
    torch.manual_seed(42)
    original = anatomy.Palm(8)
    torch.manual_seed(42)
    model = anatomy.Anatomy(8, 7)
    data = dict(
        native=torch.randint(256, (1, 1, 2, 40, 40), dtype=torch.uint8),
        index=torch.tensor([0, 0]),
        centers=torch.rand(1, 1, 2),
        features=torch.randn(1, 1, 8),
        ratio=torch.tensor([1.0, 2.0]),
        parent=torch.rand(1, 2, 2),
    )
    pred, marks = model(data, slice(None))
    torch.testing.assert_close(pred, original(data, slice(None), False), atol=0, rtol=0)
    torch.testing.assert_close(marks[0], marks[1])
    anatomy.anatomical_loss(marks, torch.zeros_like(marks)).backward()
    assert model.patch[0][0].weight.grad.abs().sum() > 0
    assert model.head[-1].weight.grad is None


def test_signed_turn_wraps_at_pi(anatomy):
    from check_palm_twist import turn

    assert turn([-1.0, 1.0], [-1.0, -1.0]) == pytest.approx(90)
    assert turn([0.0, 1.0], [1.0, 0.0]) == pytest.approx(-90)
    with pytest.raises(ValueError):
        turn([0.0, 0.0], [1.0, 0.0])


def test_patch_and_context_swaps_preserve_design_indices(anatomy):
    from check_palm_twist import intervene

    data = {name: torch.arange(3) for name in ("features", "parent", "centers", "native", "index", "ratio")}
    first = torch.tensor([0, 0, 2])
    patch = intervene(data, first, True)
    context = intervene(data, first, False)
    for k in data:
        assert torch.equal(patch[k], first if k == "native" else data[k])
        assert torch.equal(context[k], first if k in ("parent", "features", "centers") else data[k])
