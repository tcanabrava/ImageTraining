"""Reproject the two clean images and their reference annotation together for inference."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps
import torch

from center_features import distinct
import palm_features as palm
from train_attachment_shortlists import SIZE
import train_joint_grip as joint


@dataclass(frozen=True)
class Sampling:
    size: int
    zoom: float
    dx: float = 0.0
    dy: float = 0.0

    @property
    def shift(self):
        return np.array([self.dx, self.dy]) / SIZE

    def reference(self, guide, original):
        if original == self.size and self.zoom == 1 and not (self.dx or self.dy):
            return guide
        origin = np.asarray(guide["origin"][:2]) / original
        point = (origin - 0.5) * self.zoom + 0.5 + self.shift
        axis = np.asarray(guide["axes"][0][:2]) * self.zoom / original
        return dict(origin=(point * self.size).tolist(), axes=[(axis * self.size).tolist()])

    def restore(self, points):
        if self.zoom == 1:
            return points - points.new_tensor(self.shift)
        return (points - 0.5 - points.new_tensor(self.shift)) / self.zoom + 0.5

    def pixels(self, art):
        size = art.width
        if art.size != (size, size):
            raise ValueError("Expected square input")
        if self.size == size and self.zoom == 1 and not (self.dx or self.dy):
            return art
        # PIL boxes use edges. Work in continuous [0,1] and keep fractional translations.
        lo = (0.5 - (0.5 + self.shift) / self.zoom) * size
        hi = lo + size / self.zoom
        border = int(np.ceil(max(0, -lo.min(), hi.max() - size)))
        padded = ImageOps.expand(art, border=border, fill=(0, 0, 0, 0))
        box = (*(lo + border), *(hi + border))
        return padded.resize((self.size, self.size), Image.Resampling.BILINEAR, box=box)

    def inputs(self, dataset):
        root, size, scale, pairs = dataset
        images = {}
        samples = []
        for row, ref in pairs:
            for frame in (row, ref):
                path = joint.base_path(root, frame)
                if path in images:
                    continue
                art = self.pixels(joint.image(path))
                tile = art.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                images[path] = (
                    torch.from_numpy(joint.image_channels(art)),
                    torch.from_numpy(joint.image_channels(tile)),
                )
            guide = self.reference(ref["parts"][0], size)
            samples.append((row, dict(ref, parts=[guide])))
        return (root, self.size, scale / self.zoom, samples), images


def extract(dataset, seed, images=None):
    return palm.extract(dataset, seed, True, torch.zeros(distinct(dataset), 1, 2), 80, images=images)


def samplings(dataset, phase):
    _, size, scale, _ = dataset
    # Training images span 2.85 world units. The benchmark provides the scale metadata.
    zoom = scale / 2.85
    yield "resize", Sampling(384, 1)
    yield "zoom", Sampling(size, zoom)
    for name, pixels, factor in (("native", size, 1), ("matched", 384, zoom)):
        for dx, dy in ((0, 0), (-phase, -phase), (-phase, phase), (phase, -phase), (phase, phase)):
            yield name, Sampling(pixels, factor, dx, dy)
