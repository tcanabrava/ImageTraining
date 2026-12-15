from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def palm(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_palm

    return train_palm


def test_canonical_reference_shares_features_but_preserves_scale(palm):
    from palm_features import canonical

    a, b = [canonical(dict(origin=[3, 4], axes=[[3 * s, 4 * s]]), 100, 0.1) for s in (1, 2)]
    assert a[0] == b[0]
    assert (a[1], b[1]) == (0.5, 1.0)
    with pytest.raises(ValueError):
        canonical(dict(origin=[0, 0], axes=[[0, 0]]), 100, 0.1)


@pytest.mark.parametrize("polar", [False, True])
def test_design_ratio_only_changes_length(palm, polar):
    center = torch.tensor([[0.2, 0.3]]).expand(2, -1)
    axis = torch.tensor([[0.1, 0.05]]).expand(2, -1)
    delta = torch.tensor([[0.4, -0.1, 0.2, -0.3]]).expand(2, -1)
    grip, end = palm.decode(center, axis, delta, torch.tensor([1.0, 2.0]), polar).unbind(1)
    torch.testing.assert_close(grip[0], grip[1])
    torch.testing.assert_close(end[1] - grip[1], 2 * (end[0] - grip[0]))


def test_polar_components_control_length_and_direction_separately(palm):
    delta = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 1.5, 0.0], [0.0, 0.0, 0.0, 2 * np.log(2)]],
        dtype=torch.float32,
    )
    result = palm.decode(
        torch.zeros(3, 2), torch.tensor([[1.0, 0.0]]).expand(3, -1), delta, torch.ones(3), True
    )
    torch.testing.assert_close(result[:, 1], torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]]))


@pytest.mark.parametrize("axis", [[0.0, 20.0], [30.0, -19.0], [0.0, 0.0], [200.0, 10.0], [1.0, 0.0]])
def test_basis_tracks_native_rotation_shear_and_scale_limits(palm, axis):
    from palm_masks import corrected_basis, project_basis
    from train_mpfb_weapon_guides import correct_guide

    prior = dict(origin=[5.0, 4.0, 3.0], axes=[[14.0, 3.0, 1.0], [1.0, -5.0, 0.0], [0.0, 2.0, 0.0]])
    target = correct_guide(prior, np.zeros(2), np.array(axis))
    size = 128
    predicted = corrected_basis(
        torch.tensor(project_basis(prior)[None] / size),
        torch.tensor([axis], dtype=torch.float64) / size,
        size,
    )
    np.testing.assert_allclose(predicted[0].numpy() * size, project_basis(target), atol=1e-8)


def test_sampling_pixel_centers_and_gradient(palm):
    from palm_masks import warp

    art = torch.zeros(1, 16, 16)
    art[:, 3:9, 3:6] = 1
    basis = torch.eye(2)[None]
    origin = torch.tensor([[0.25, 0.25]])
    shifted = torch.tensor([[0.375, 0.25]], requires_grad=True)
    mask = warp(art, origin, basis, basis, shifted, 16)
    torch.testing.assert_close(mask, art.roll(2, 2))
    (mask * torch.arange(16)).sum().backward()
    assert shifted.grad[0, 0] > 0


def test_geometry_only_batch_has_no_mask_gradient(palm):
    points = torch.rand(2, 2, 2, requires_grad=True)
    loss = palm.mask_loss(points, torch.tensor([0, 1]), {"lookup": torch.tensor([-1, -1])}, {})
    loss.backward()
    assert not points.grad.any()


def test_distance_term_gives_disjoint_mask_a_translation_gradient(palm):
    side = 32
    art = torch.zeros(1, side, side, dtype=torch.uint8)
    art[:, 10:17, 5:9] = 255
    target = art.roll(13, 2)
    distance = (18 - torch.arange(side)).clamp_min(0).float().expand_as(art) / side
    data = dict(
        lookup=torch.tensor([0, -1]),
        size=side,
        source=torch.tensor([0]),
        art=art,
        origin=torch.tensor([[0.2, 0.5]]),
        basis=torch.eye(2)[None],
        prior=torch.eye(2)[None],
        target=target,
        distance=distance,
    )
    cfg = dict(mask_side=side, mask_weight=0.25, distance_weight=0.1)
    delta = torch.tensor(0.01, requires_grad=True)
    points = torch.tensor([[[0.2, 0.5], [1.2, 0.5]]]).expand(2, -1, -1) + delta * torch.tensor([1.0, 0.0])
    loss = palm.mask_loss(points, torch.tensor([0, 1]), data, cfg)
    loss.backward()
    assert delta.grad < 0
