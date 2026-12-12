"""Joint heatmaps for the aligned-reference fitter."""
import math

LANDMARKS = (
    "head", "neck01", "shoulder01.L", "shoulder01.R", "lowerarm01.L", "lowerarm01.R",
    "wrist.L", "wrist.R", "upperleg01.L", "upperleg01.R", "lowerleg01.L", "lowerleg01.R",
    "foot.L", "foot.R", "toe1-1.L", "toe1-1.R",
)


def heatmaps(joints, height, width, *, device):
    import torch  # Landmark names are also imported by the Blender renderer.

    if not isinstance(joints, dict) or set(joints) != set(LANDMARKS):
        raise ValueError("Pose fitting requires all 16 projected body joints per target frame")
    coords = [joints[name] for name in LANDMARKS]
    if any(not isinstance(point, (list, tuple)) or len(point) != 2 or
           any(type(value) not in (int, float) or not math.isfinite(value) for value in point)
           for point in coords):
        raise ValueError("Projected joints must be finite x/y pairs in normalized image coordinates")
    centers = torch.tensor(coords, dtype=torch.float32, device=device)
    x = torch.arange(width, device=device) + 0.5
    y = torch.arange(height, device=device) + 0.5
    dx = x[None, None, :] - centers[:, 0, None, None] * width
    dy = y[None, :, None] - centers[:, 1, None, None] * height
    sigma = 0.025 * min(height, width)
    return torch.exp(-(dx.square() + dy.square()) / (2 * sigma**2))
