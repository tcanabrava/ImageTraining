from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from equipment_fitter.rgba_roundtrip import fidelity, reconstruct
from equipment_fitter.tensors import image_tensor


def test_boundary_score_detects_one_pixel_shift():
    target = torch.zeros(4, 8, 8)
    target[:, 2:6, 3] = 1
    identical = fidelity([target], [target])
    assert identical["boundary_f1"] == 1
    assert identical["soft_target_foreground_composite_mae"] == 0

    shifted = torch.roll(target, 1, dims=2)
    changed = fidelity([shifted], [target])
    assert changed["boundary_f1"] == 0
    assert changed["alpha_iou"] == 0
    assert changed["soft_target_foreground_composite_mae"] == pytest.approx(1)


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_reconstruct_preserves_visible_pixels_with_identity_codec(scale):
    class IdentityCodec:
        def encode(self, tensor):
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: tensor))

        def decode(self, latent):
            return SimpleNamespace(sample=latent)

    image = Image.new("RGBA", (16, 16), (250, 1, 12, 0))
    image.putpixel((7, 9), (200, 30, 100, 255))
    result, latent_shape = reconstruct(IdentityCodec(), image, scale, torch.device("cpu"), torch.float32)
    assert latent_shape == [4, 1, 16 * scale, 16 * scale]
    assert result.getpixel((0, 0)) == (0, 0, 0, 0)
    scores = fidelity([image_tensor(result)], [image_tensor(image)])
    assert scores["boundary_f1"] == 1
    assert scores["target_foreground_composite_mae"] == 0
