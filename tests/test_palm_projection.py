from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch


@pytest.fixture
def local(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import palm_projection

    return palm_projection


def test_native_rotation_is_about_the_grip_with_downward_y(local):
    image = Image.new("RGBA", (384, 384))
    image.putpixel((15, 31), (255, 255, 255, 255))
    # Cross the left edge so an accidental clamp would change the sampled position.
    grip = torch.tensor([15.5, 23.5])
    patch, start = local.native_window(image, grip)
    basis = local.rotation(torch.tensor([0.0, torch.pi / 2]))
    values = local.sample(
        patch.expand(2, -1, -1, -1), (grip - start).expand(2, -1), torch.full((2,), 384.0), basis
    )[:, 1]
    xy = (local.joint.grid(local.SIDE) - 0.5) * local.FRACTION * 384
    centroids = (values[:, None] * xy).sum((2, 3)) / values.sum((1, 2))[:, None]
    torch.testing.assert_close(centroids, torch.tensor([[0.0, 8.0], [8.0, 0.0]]), rtol=0, atol=0.12)


def test_refinement_restores_pixel_frame(local):
    from refine_palm import refine

    def fake(patches):
        return torch.tensor([[0.01, -0.02]]), torch.tensor([[1.0, 0.0]]), torch.eye(3)[None]

    image = Image.new("RGBA", (576, 576))
    grip, direction, axes = refine(fake, [image], [[80, 120, 0, 45]])
    np.testing.assert_allclose(grip, [[91.52, 125.76]], atol=0.0001)
    np.testing.assert_allclose(direction, [[0.0, 1.0]], atol=1e-6)
    np.testing.assert_allclose(axes, [[[0, 1, 0], [-1, 0, 0], [0, 0, 1]]], atol=1e-6)


def test_orthogonal_projection_preserves_handedness(local):
    from refine_palm import orthogonal

    m = torch.diag_embed(torch.tensor([[1.0, 0.8, -0.4], [2.0, 1.0, 0.5]]))
    proper = orthogonal(m)
    torch.testing.assert_close(proper @ proper.transpose(1, 2), torch.eye(3).expand_as(proper))
    torch.testing.assert_close(torch.linalg.det(proper), torch.ones(2))


def test_perfect_unit_axes_reconstruct_basis_across_design_scales(local):
    from check_palm_projection import components, guide
    from refine_palm import projection
    from measure_mpfb_equipment_variations import project_basis

    rng = np.random.default_rng(42)
    for _ in range(32):
        neutral, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        sizes = rng.uniform([100, 7, 1], [140, 28, 5])[:, None]
        target = dict(axes=(rotation * sizes / [1.0, 1.0, 220.0]).tolist())
        source = dict(axes=(neutral * sizes / [1.0, 1.0, 220.0]).tolist())
        length, along, shear, width = components(target)
        recovered = projection(local.unit_axes(target, 220), source, 220)
        np.testing.assert_allclose(recovered, [length, shear, width], atol=1e-8)
        result = guide([0, 0], recovered[0], along, *recovered[1:])
        np.testing.assert_allclose(project_basis(result), project_basis(target), atol=1e-8)


def test_screen_and_rotated_losses_are_differentiable(local):
    model = local.LocalPalm()
    data = dict(
        axes=torch.eye(3).expand(4, -1, -1),
        size=torch.full((4,), 576.0),
        grip=torch.full((4, 2), 56.0),
        patches=torch.randint(256, (4, 2, 112, 112), dtype=torch.uint8),
    )
    for aligned in (False, True):
        model.zero_grad()
        loss = local.batch_loss(model, data, torch.arange(4), aligned, torch.randn(4, 3))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_ensemble_retains_width_and_sign_through_flip(local):
    from measure_palm_projection import ensemble

    assert ensemble([[1, 2, 3, 4, 5, -4], [2, 3, 4, 5, 6, 3]]) == [1.5, 2.5, 3.5, 4.5, 5.5, -3.5]
    assert ensemble([[1, 2, 3, 4], [2, 3, 4, 5]]) == [1.5, 2.5, 3.5, 4.5]


def test_relative_warp_uses_only_two_neutral_marks(local):
    from refine_palm import two_mark_pose, two_mark_source
    from measure_palm_projection import fitted
    from measure_mpfb_equipment_variations import project_basis

    rng = np.random.default_rng(16)
    for _ in range(25):
        a, b = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2)]
        sizes = np.array([[120], [17], [0.21 * 17]])
        original, target = [dict(origin=[80.0, 40.0], axes=(r * sizes).tolist()) for r in (a, b)]
        source_axis = original["axes"][0][:2]
        source = two_mark_source(dict(origin=original["origin"], axes=[source_axis]))
        d = b[0, :2] / np.linalg.norm(b[0, :2])
        p = two_mark_pose([0, 0, 1, 1], np.array([60.0, 30.0]), d, b, a, source_axis, True)
        relative = project_basis(fitted(None, p)) @ np.linalg.inv(project_basis(source))
        expected = project_basis(target) @ np.linalg.inv(project_basis(original))
        np.testing.assert_allclose(relative, expected, atol=1e-8)


def test_input_collisions_count_every_pair_of_a_repeated_frame(local):
    from check_projection_split import collisions

    def row(angle):
        r = np.deg2rad(angle)
        return dict(parts=[dict(axes=[[np.cos(r), np.sin(r), 0.0]])])

    result = collisions({"a": [row(-170), row(170), row(180)], "b": [row(5)]})
    assert (result["groups"], result["frames"], result["pairs"]) == (1, 3, 3)
    assert result["max_degrees"] == pytest.approx(20)
    assert result["mean_degrees"] == pytest.approx(40 / 3)


def test_frozen_policy_tracks_neutral_data_requirements(local, tmp_path, monkeypatch):
    from equipment_fitter.data import save_json
    import measure_palm_projection as experiment

    monkeypatch.setattr(experiment, "OUTPUT", tmp_path)
    root = tmp_path / "development"
    path = root / "predictions.json"
    values = {
        "baseline": [1] * 4,
        "large_joint": [2] * 4,
        "large_full": [3] * 6,
        "marks": [4] * 6,
        "relative": [5] * 6,
    }
    save_json(path, dict(records={42: {"example": values}}, config=local.joint.read(local.CONFIG), hashes={}))
    scores = dict(zip(values, [0.25, 0.35, 0.65, 0.5, 0.55], strict=True))
    save_json(
        root / "comparison.json",
        dict(
            prediction_sha256=experiment.digest(path), overall={k: dict(visible=v) for k, v in scores.items()}
        ),
    )
    p = experiment.select()
    assert (p["selected"], p["automatic"], p["coordinates"]) == ("large_full", "relative", "large_joint")
    path.write_text("{}")
    with pytest.raises(ValueError, match="predictions changed"):
        experiment.select()


def test_disagreement_only_uses_grips_and_scales_with_canvas(local):
    from check_palm_disagreement import disagreements

    first = {"one": [0.0, 0.0], "two": [2.0, 3.0]}
    second = {"one": [3.0, 4.0], "two": [5.0, 6.0]}
    assert disagreements(first, second, 100)["flagged"] == [dict(frame="one", distance_px=5.0)]
    assert disagreements(first, second, 200)["flagged"] == []
    with pytest.raises(ValueError, match="same frames"):
        disagreements(first, {}, 100)
