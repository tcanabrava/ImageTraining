from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch


@pytest.fixture
def dense(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_dense_palm

    return train_dense_palm


def test_transverse_weight_exchange_affects_only_perpendicular_error(dense):
    target = torch.tensor([[[0.0, 0.0], [0.2, 0.0]]])

    def delta(offset):
        predicted = target[:, None] + torch.tensor(offset)
        args = predicted, torch.zeros(1, 1), torch.zeros(1, 1, 2), target
        old = dense.joint.objective(*args)
        grip = dense.joint.objective(*args, transverse_weights=(9, 1))
        end = dense.joint.objective(*args, transverse_weights=(1, 9))
        torch.testing.assert_close((grip + end) / 2, old)
        return (grip - old).item()

    assert delta([[0.01, 0], [0, 0]]) == pytest.approx(0, abs=1e-6)
    assert delta([[0, 0.01], [0, 0]]) == pytest.approx(0.04, abs=1e-6)
    assert delta([[0, 0], [0, 0.01]]) == pytest.approx(-0.04, abs=1e-6)


def test_sampling_pixel_centers_and_axis_round_trip(dense):
    from palm_sampling import Sampling

    original = 200
    art = Image.new("RGBA", (original, original))
    art.putpixel((52, 107), (255, 255, 255, 255))
    guide = dict(origin=[52.5, 107.5], axes=[[25.0, 12.5]])
    for sampling in (Sampling(200, 1), Sampling(152, 2.64 / 2.85, 0.5, -0.5)):
        marker = sampling.reference(guide, original)
        mask = np.asarray(sampling.pixels(art).getchannel("A"))
        yy, xx = np.indices(mask.shape)
        centroid = [np.average(coord + 0.5, weights=mask) for coord in [xx, yy]]
        np.testing.assert_allclose(marker["origin"], centroid, atol=0.15)
        points = torch.tensor(dense.joint.points(marker, sampling.size))
        np.testing.assert_allclose(sampling.restore(points), dense.joint.points(guide, original), atol=1e-10)


def test_local_readout_tracks_subpixel_motion_and_backpropagates(dense):
    offsets = (dense.joint.grid(20).flatten(1).T - 0.5) * 0.20
    true = torch.tensor([[0.0, 0.0], [0.013, -0.028]])
    logits = (-0.5 * ((true[:, None] - offsets) / 0.012).square().sum(-1)).requires_grad_()
    delta, prob = dense.readout(logits, offsets)
    torch.testing.assert_close(delta, true, atol=1e-6, rtol=0)
    torch.testing.assert_close(prob.sum(1), torch.ones(2))
    delta.sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_outside_crop_does_not_create_border_heatmap_target(dense):
    offsets = (dense.joint.grid(20).flatten(1).T - 0.5) * 0.20
    logits = torch.zeros(2, 400, requires_grad=True)
    truth = torch.tensor([[0.04, -0.03], [0.12, 0.04]])
    loss = dense.distribution_loss(logits, offsets, truth, 0.012)
    loss.backward()
    assert logits.grad[0].abs().sum() > 0 and logits.grad[1].abs().sum() == 0
    assert dense.distribution_loss(logits, offsets, truth + 1, 0.012).item() == 0


def test_spatial_prediction_shares_grip_and_scales_axis(dense):
    model = dense.SpatialPalm(8, 0.012)
    batch = dict(
        index=torch.tensor([0, 0]),
        ratio=torch.tensor([0.75, 1.5]),
        parent=torch.tensor([[[0.5, 0.5], [0.6, 0.5]]]),
        features=torch.randn(1, 1, 8),
        centers=torch.tensor([[[0.51, 0.52]]]),
        native=torch.randint(256, (1, 1, 2, 80, 80)),
    )
    truth = batch["parent"].expand(2, -1, -1)
    pred, aux = model.training_prediction(batch, slice(None), truth)
    torch.testing.assert_close(pred, model(batch, slice(None)))
    torch.testing.assert_close(pred[0, 0], pred[1, 0])
    torch.testing.assert_close(2 * (pred[0, 1] - pred[0, 0]), pred[1, 1] - pred[1, 0])
    (aux + pred.square().sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("replace", [True, False])
def test_clean_images_and_design_pairs_use_distinct_offsets(dense, replace):
    from dense_palm_features import merge, POSE_KEYS

    base = {k: torch.arange(3) for k in POSE_KEYS}
    base.update(
        index=torch.arange(3).repeat_interleave(2),
        ratio=torch.arange(6),
        truth=torch.arange(6),
        sweeps=torch.tensor([[2, 4], [3, 5]]),
        original=2,
        seed=1,
        config={},
        parent_sha256="hash",
    )
    added = {k: torch.tensor([7, 8]) for k in POSE_KEYS}
    added.update(
        index=torch.tensor([0, 0, 1, 1]),
        ratio=torch.arange(4),
        truth=torch.arange(4),
        sweeps=torch.tensor([[0, 2], [1, 3]]),
    )
    result = merge(base, added, replace)
    assert len(result["sweeps"]) == (2 if replace else 4)
    pair = result["sweeps"][-1]
    assert result["high"][result["index"][pair]].tolist() == [7, 8]
    assert result["ratio"][pair].tolist() == [1, 3]


def test_readout_ablation_preserves_all_common_parameters(dense):
    torch.manual_seed(7)
    a = dense.SpatialPalm(8, 0.012)
    torch.manual_seed(7)
    b = dense.SpatialPalm(8, 0.012, regress=True)
    for k, t in a.state_dict().items():
        assert torch.equal(t, b.state_dict()[k])
    assert set(b.state_dict()) - set(a.state_dict()) == {"regression.weight", "regression.bias"}


def test_identity_restores_even_points_near_canvas_edge_exactly(dense):
    from palm_sampling import Sampling

    values = torch.tensor([[0.01, 0.2], [-0.0002, 0.96]])
    assert torch.equal(Sampling(576, 1).restore(values), values)


def test_cli_builds_target_without_labels(dense, tmp_path):
    import predict_palm as cli

    path = tmp_path / "clean.png"
    Image.new("RGBA", (64, 64), (30, 40, 50, 128)).save(path)
    dataset, images = cli.inputs(path, [path], [4, 6], [9, 16])
    root, size, scale, pairs = dataset
    assert scale is None and size == 64
    row, ref = pairs[0]
    assert set(row) == {"folder"}
    np.testing.assert_array_equal(ref["parts"][0]["axes"][0], [5, 10])
    assert images[dense.joint.base_path(root, row)][0].shape == (2, 64, 64)
    with pytest.raises(ValueError, match="distinct"):
        cli.inputs(path, [path], [4, 6], [4, 6])
    with pytest.raises(ValueError, match="finite"):
        cli.inputs(path, [path], [4, 6], [float("inf"), 5])


def test_selection_uses_only_development_and_rejects_changed_control(dense, monkeypatch, tmp_path):
    import measure_dense_palm as measure
    from equipment_fitter.data import save_json

    monkeypatch.setattr(measure.dense, "OUTPUT", tmp_path / "dense")
    monkeypatch.setattr(measure.loss, "OUTPUT", tmp_path / "loss")
    sources = [
        (
            measure.loss.OUTPUT / "development",
            measure.loss.CONFIG,
            ["grip", "end", "mask", "resize", "zoom", "matched", "shifts", "registered"],
        ),
        (measure.dense.OUTPUT / "original", dense.CONFIG, measure.ORIGINAL),
        (measure.dense.OUTPUT / "expanded", dense.CONFIG, measure.EXPANDED),
    ]
    checkpoint = tmp_path / "example.pt"
    checkpoint.write_bytes(b"example")
    hashes = {str(checkpoint): measure.digest(checkpoint)}
    for root, config, methods in sources:
        frozen = root / "predictions.json"
        save_json(frozen, dict(config=dense.joint.read(config), hashes=hashes))
        scores = {m: dict(visible=0.3 if m == "spatial_original" else 0.1) for m in ("baseline", *methods)}
        save_json(root / "comparison.json", dict(overall=scores, prediction_sha256=measure.digest(frozen)))
    measure.select()
    policy = dense.joint.read(dense.OUTPUT / "selection.json")
    assert policy["selected"] == "spatial_original"
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Different checkpoint"):
        measure.select()
    checkpoint.write_bytes(b"example")
    report = root / "comparison.json"
    changed = dense.joint.read(report)
    changed["overall"]["baseline"]["visible"] = 0.2
    save_json(report, changed)
    with pytest.raises(ValueError, match="baseline"):
        measure.select()


def test_exchange_preserves_the_projected_axis_and_allocates_the_gain(dense):
    from check_dense_components import exchange, effects

    result = exchange([1, 2, 3, 4], [5, 6, 7, 8])
    assert result == dict(new_grip=[5, 6, 3, 4], new_axis=[1, 2, 7, 8])
    measured = effects(
        [
            dict(
                pooled=dict(visible=0.1),
                new_grip=dict(visible=0.3),
                new_axis=dict(visible=0.2),
                spatial=dict(visible=0.6),
            )
        ]
    )
    assert measured["grip_gain"] == pytest.approx(0.3)
    assert measured["axis_gain"] == pytest.approx(0.2)


def test_review_binary_mask_roundtrip(dense):
    import base64
    import zlib
    from palm_review import encode

    m = np.eye(9, dtype=bool)
    packed = zlib.decompress(base64.b64decode(encode(m)))
    np.testing.assert_array_equal(np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[: m.size], m.flatten())


def test_cli_pads_partial_batch_without_exporting_dummy_frames(dense, monkeypatch, tmp_path):
    import predict_palm as cli

    path = tmp_path / "frame.png"
    Image.new("RGBA", (64, 64), (70, 50, 90, 255)).save(path)

    def fake_extract(dataset, seed, images):
        assert len(dataset[-1]) == dense.joint.EXTRACT_BATCH
        assert len(images) == dense.joint.EXTRACT_BATCH + 1
        return dict(parent_sha256="hash")

    def mock_model(*args):
        return torch.tensor([[[0.25, 0.5], [0.5, 0.5]]]).expand(dense.joint.EXTRACT_BATCH, -1, -1)

    monkeypatch.setattr(cli, "extract", fake_extract)
    monkeypatch.setattr(cli, "trained", lambda *args: mock_model)
    result = cli.predict(path, [path], [16, 32], [32, 32], "spatial_expanded", 42)
    assert len(result["frames"]) == 1
    assert result["frames"][0]["grip"] == [16.0, 32.0]
    assert result["frames"][0]["direction"] == [1.0, 0.0]
