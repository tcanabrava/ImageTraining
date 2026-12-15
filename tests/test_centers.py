from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch


@pytest.fixture
def centers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import center_features

    return center_features


def test_training_shifts_cancel_and_have_expected_lengths(centers):
    config = dict(radii=[0.02, 0.06])
    shifts = centers.training_offsets(9, config, torch.Generator().manual_seed(7))
    assert shifts.shape == (9, 5, 2)
    torch.testing.assert_close(shifts.mean(1), torch.zeros(9, 2))
    torch.testing.assert_close(
        shifts.norm(dim=-1), torch.tensor([[0.0, 0.02, 0.06, 0.02, 0.06]]).expand(9, -1)
    )


def test_augmented_rows_keep_original_design_and_parent(centers, tmp_path, monkeypatch):
    monkeypatch.setattr(centers, "OUTPUT", tmp_path)
    cfg = dict(shift_probability=1, offset_seed=7)
    values = torch.arange(10).reshape(2, 5, 1)
    torch.save(
        dict(centers=values, features=values, native=values, config=cfg, parent_sha256="hash"),
        tmp_path / "crops-42.pt",
    )
    data = dict(
        seed=42,
        parent_sha256="hash",
        parent=torch.tensor([10, 20]),
        index=torch.tensor([0, 1, 1]),
        ratio=torch.tensor([1.0, 2.0, 3.0]),
    )
    build = centers.make_augment(data, cfg)
    batch = build(43)(data)
    ids = batch["index"]
    assert ids[1] == ids[2]
    assert (ids % 5 > 0).all()
    assert torch.equal(batch["parent"][ids], data["parent"][data["index"]])
    assert torch.equal(batch["ratio"], data["ratio"])
    assert torch.equal(ids, build(43)(data)["index"])
    assert torch.equal(centers.choose(torch.arange(2), 5, 0, torch.Generator()), torch.tensor([0, 5]))


def test_offset_resamples_features_and_pixels_without_changing_parent(centers, tmp_path):
    joint = centers.joint

    class Encoder:
        locations = joint.grid(40)

        def encode(self, *args):
            return self.locations[None]

        def inference(self, *args):
            logits = torch.full((1, 1, 40, 40), -100.0)
            logits[0, 0, 15, 12] = 1.0
            return logits, torch.tensor([[[0.45, 0.5], [0.55, 0.6]]])

    ramp = np.tile(np.arange(80, dtype=np.uint8), (80, 1))
    Image.fromarray(ramp).save(tmp_path / "base.png")
    row = dict(folder="item", category="sword", parts=[dict(origin=[4, 5], axes=[[10, 20]])])
    dataset = tmp_path, 80, 2.85, [(row, row)]
    cfg = dict(patch_fraction=0.2, patch_side=16)
    old = joint.extract(Encoder(), dataset, cfg)
    offsets = centers.stress_offsets(1, 0.05)
    pack = joint.extract(Encoder(), dataset, cfg, offsets)
    torch.testing.assert_close(pack["parent"], old["parent"])
    torch.testing.assert_close(pack["centers"], old["centers"][:, 1:2] + offsets)
    torch.testing.assert_close(pack["features"][:, 0], old["features"][:, 1])
    torch.testing.assert_close(pack["features"][:, :, -9:-7], pack["centers"])
    torch.testing.assert_close(pack["features"][:, :, -3:], torch.tensor([0.0, 1.0, 0.0]).expand(1, 5, 3))
    assert torch.all(pack["native"][:, 1, 0] == pack["native"][:, 0, 0] + 4)


def test_stress_response_is_distinct_from_target_error(centers):
    from measure_centers import stability

    truth = np.array([1.0, 2.0])
    position = truth + np.array([3.0, 4.0])
    fixed = np.stack([position] * 4)
    assert stability(truth, position, fixed) == dict(stress_grip_px=5.0, response_px=0.0)


def test_channel_interventions_keep_the_decoder_anchor_shifted(centers):
    from check_center_response import mix, contributions

    base = {k: torch.zeros(2, 1, 16) for k in ("native", "features", "centers")}
    shifted = {k: torch.ones_like(x) for k, x in base.items()}
    coords = mix(base, shifted, 4)
    assert coords["centers"].eq(1).all()
    assert coords["native"].eq(0).all()
    assert coords["features"][..., -7:-3].eq(1).all()
    assert coords["features"][..., :-7].eq(0).all()
    assert coords["features"][..., -3:].eq(0).all()
    assert base["features"].sum() == 0
    values = [float(bool(i & 1)) + 2 * float(i & 6 == 6) for i in range(8)]
    assert contributions(values) == pytest.approx(dict(patch=1.0, local=1.0, coordinates=1.0))


def test_gate_has_a_fixed_threshold(centers):
    from check_center_gate import gate

    assert gate(0.0249, 0.025) == "plain"
    assert gate(0.025, 0.025) == "shift"
