"""Learn attachment motion and visibility while sampling colors from the supplied item."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops
import torch
from torch import nn
from torch.nn import functional as F

from equipment_fitter.model import EquipmentUNet


CATEGORIES = ("sword", "axe", "shield", "armor")
BODY_SIZE = 112
MASK_SIZE = 112
PART_LIMIT = 5


def build_visibility_model():
    return EquipmentUNet(width=8, output_channels=1, input_channels=3 + len(CATEGORIES))


def image_channels(image):
    gray = np.asarray(image.convert("L"), dtype=np.uint16)
    alpha = np.asarray(image.getchannel("A"))
    return np.stack(((gray * alpha // 255).astype(np.uint8), alpha))


@lru_cache(maxsize=4096)
def body_tile(path):
    with Image.open(path) as image:
        body = image.convert("RGBA").resize((BODY_SIZE, BODY_SIZE), Image.Resampling.BILINEAR)
    return torch.from_numpy(image_channels(body))


def scaled_guide(guide, size, ortho_scale):
    units = np.array([size, size, ortho_scale])
    origin = np.array(guide["origin"]) / units
    axes = np.array(guide["axes"]) / units
    return torch.tensor(np.vstack((origin, axes)), dtype=torch.float32)


def native_guide(guide, size, ortho_scale):
    units = np.array([size, size, ortho_scale])
    origin, *axes = (guide.detach().cpu().numpy() * units).tolist()
    return {"origin": origin, "axes": axes}


def attachment_code(category, part):
    indices = torch.tensor([CATEGORIES.index(category), len(CATEGORIES) + part])
    code = torch.zeros(len(CATEGORIES) + PART_LIMIT)
    return code.scatter_(0, indices, 1)


def rotation_matrix(values):
    first, second = values.reshape(-1, 2, 3).unbind(dim=1)
    x = F.normalize(first, dim=1)
    y = F.normalize(second - (x * second).sum(dim=1, keepdim=True) * x, dim=1)
    z = torch.linalg.cross(x, y, dim=1)
    return torch.stack((x, y, z), dim=2)


class PlacementModel(nn.Module):
    """Predict motion of a reference mount from a pair of clean body frames."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 12, 5, stride=2, padding=2), nn.GroupNorm(4, 12), nn.SiLU(),
            nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.GroupNorm(4, 20), nn.SiLU(),
            nn.Conv2d(20, 28, 3, stride=2, padding=1), nn.GroupNorm(4, 28), nn.SiLU(),
            nn.Conv2d(28, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.AdaptiveAvgPool2d((6, 6)), nn.Flatten(), nn.Linear(32 * 36, 112), nn.SiLU(),
        )
        self.predict = nn.Sequential(
            nn.Linear(224 + 12 + len(CATEGORIES) + PART_LIMIT, 144), nn.LayerNorm(144), nn.SiLU(),
            nn.Linear(144, 96), nn.SiLU(), nn.Linear(96, 9),
        )
        self.register_buffer("identity", torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self, body, reference_body, source, code):
        body_features, reference_features = self.encoder(torch.cat((body, reference_body), dim=0)).chunk(2)
        normalized_axes = F.normalize(source[:, 1:], dim=2)
        conditioning = torch.cat((source[:, 0], normalized_axes.flatten(1), code), dim=1)
        inputs = torch.cat((body_features, body_features - reference_features, conditioning), dim=1)
        translation, rotation = self.predict(inputs).split((3, 6), dim=1)
        origin = source[:, 0] + translation * 0.24
        axes = source[:, 1:] @ rotation_matrix(rotation + self.identity).transpose(1, 2)
        return torch.cat((origin.unsqueeze(1), axes), dim=1)


def placement_loss(prediction, target):
    origin = (prediction[:, 0] - target[:, 0]).abs()
    rotation = F.mse_loss(F.normalize(prediction[:, 1:], dim=2), F.normalize(target[:, 1:], dim=2))
    return 7 * origin[:, :2].mean() + 2 * origin[:, 2].mean() + rotation


def part_box(image):
    bounds = image.getchannel("A").getbbox()
    if bounds is None:
        return None
    left, top, right, bottom = bounds
    length = max(28, int(max(right - left, bottom - top) * 1.4) + 10)
    x = (left + right - length) // 2
    y = (top + bottom - length) // 2
    return x, y, x + length, y + length


def mask_inputs(body, layer, box, category):
    dimensions = (MASK_SIZE, MASK_SIZE)
    body_crop = body.crop(box).resize(dimensions, Image.Resampling.BILINEAR)
    item_alpha = layer.getchannel("A").crop(box).resize(dimensions, Image.Resampling.BILINEAR)
    code = np.zeros((len(CATEGORIES), MASK_SIZE, MASK_SIZE), dtype=np.uint8)
    code[CATEGORIES.index(category)] = 255
    return torch.from_numpy(np.concatenate((image_channels(body_crop), np.asarray(item_alpha)[None], code)))


def visibility_loss(logits, data, target):
    gear_coverage = data[:, 2:3]
    occlusion_region = data[:, 1:2]
    weights = gear_coverage * occlusion_region
    fraction = (target / gear_coverage.clamp_min(1 / 255)).clamp(0, 1)
    loss = F.binary_cross_entropy_with_logits(logits, fraction, reduction="none")
    # Equal weight to visible and hidden equipment where both classes occur.
    visible = weights * fraction
    hidden = weights * (1 - fraction)
    return ((loss * visible).sum() / visible.sum().clamp_min(1)
            + (loss * hidden).sum() / hidden.sum().clamp_min(1)) * 0.5


@torch.no_grad()
def apply_visibility(model, body, layer, category, device, threshold=0.5):
    if threshold == 0:
        return layer
    box = part_box(layer)
    if box is None:
        return layer
    sample = mask_inputs(body, layer, box, category).to(device, dtype=torch.float32) / 255
    scores = model(sample.unsqueeze(0)).sigmoid()[0, 0].cpu().numpy()
    probabilities = Image.fromarray(scores).resize((box[2] - box[0], box[3] - box[1]), Image.Resampling.BILINEAR)
    body_alpha = np.array(body.getchannel("A").crop(box), dtype=np.float32) / 255
    confidence = np.asarray(probabilities)
    visibility = 1 - body_alpha * (confidence < threshold)
    crop = Image.fromarray(np.rint(255 * visibility).astype(np.uint8))
    keep = Image.new("L", layer.size, 255)
    keep.paste(crop, box[:2])
    result = layer.copy()
    result.putalpha(ImageChops.multiply(layer.getchannel("A"), keep))
    return result
