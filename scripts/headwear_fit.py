"""Local head-position estimates for reusable rigid headwear placement."""

import numpy as np
from PIL import Image


CROP_SIZE = 48


def search_radius(size):
    return max(6, round(max(size) * 0.20))


def head_crop(image, center):
    radius = search_radius(image.size)
    x, y = np.floor(center).astype(int)
    crop = image.crop((x - radius, y - radius, x + radius, y + radius))
    return crop, np.array([x, y]), radius


def crop_features(crop):
    crop = crop.resize((CROP_SIZE, CROP_SIZE), Image.Resampling.BILINEAR)
    alpha = np.asarray(crop.getchannel("A"))
    luma = np.asarray(crop.convert("L"), dtype=np.uint16) * alpha // 255
    return np.stack((luma.astype(np.uint8), alpha))


def model_instance(channels=2):
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(channels, 16, 5, padding=2, stride=2), nn.SiLU(),
        nn.Conv2d(16, 24, 3, padding=1, stride=2), nn.SiLU(),
        nn.Conv2d(24, 32, 3, padding=1, stride=2), nn.SiLU(),
        nn.Flatten(), nn.Linear(32 * (CROP_SIZE // 8)**2, 48), nn.SiLU(), nn.Linear(48, 2),
    )


def estimate_heads(images, center, model=None):
    crops = [head_crop(image, center) for image in images]
    visible = np.array([crop.getchannel("A").getextrema()[1] >= 128 for crop, _, _ in crops])
    if model is not None:
        import torch

        features = torch.from_numpy(np.stack([crop_features(crop) for crop, _, _ in crops])).float() / 255
        with torch.inference_mode():
            estimates = model(features).numpy()
        return np.array([origin + estimate * radius for estimate, (_, origin, radius) in zip(estimates, crops)]), visible

    points = []
    for (crop, origin, radius), is_visible in zip(crops, visible):
        if not is_visible:
            points.append(origin)
            continue
        rows, columns = np.nonzero(np.asarray(crop.getchannel("A")) >= 128)
        top = rows.min()
        band = columns[rows < top + max(2, round(radius * 0.2))]
        points.append(origin - radius + np.array([(band.min() + band.max() + 1) / 2, top + 0.5]))
    return np.array(points), visible


def estimate_displacements(images, reference, center, model=None, *, pairwise=False, motion_weight=1.0):
    if not pairwise:
        positions, visible = estimate_heads(images, center, model)
        return positions - positions[reference], visible & visible[reference]

    import torch

    crops = [head_crop(image, center)[0] for image in images]
    visible = np.array([crop.getchannel("A").getextrema()[1] >= 128 for crop in crops])
    features = torch.from_numpy(np.stack([crop_features(crop) for crop in crops])).float() / 255
    pairs = torch.cat((features[reference:reference + 1].expand_as(features), features), dim=1)
    with torch.inference_mode():
        movement = model(pairs).numpy()
    # Subtract the model's zero-motion estimate for this particular reference crop.
    return (movement - movement[reference]) * search_radius(images[reference].size) * motion_weight, visible & visible[reference]


def estimate_tracks(images, marks, model=None, *, pairwise=False, motion_weight=1.0):
    # Each marked head is compared only with frames where it is a neighboring mark.
    points = np.full((len(images), len(marks), 2), np.nan)
    visible = np.zeros(points.shape[:2], dtype=bool)
    for index, (frame, x, y) in enumerate(marks):
        first = marks[index - 1][0] + 1 if index else 0
        last = marks[index + 1][0] if index + 1 < len(marks) else len(images)
        delta, valid = estimate_displacements(images[first:last], frame - first, (x, y), model,
                                              pairwise=pairwise, motion_weight=motion_weight)
        points[first:last, index] = np.array([x, y]) + delta
        visible[first:last, index] = valid & (np.linalg.norm(delta, axis=1) <= search_radius(images[frame].size))
    return points, visible
