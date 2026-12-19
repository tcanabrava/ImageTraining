"""Compare ankle and toe assignments using image-plane motion."""

import numpy as np

from leg_track import path_indices


def assignments(points, original):
    feet = points[:, 12:16].reshape(-1, 2, 2, 2)
    options = np.stack((feet, feet[:, :, ::-1]), axis=1)
    # The tracker accumulates relative angles on the final axis. Use independent pixel coordinates.
    features = options.reshape(len(points), 2, 8, 1)
    indices = path_indices(features, np.zeros((len(points), 2)), 1)
    if indices.sum() * 2 > len(indices):
        indices = 1 - indices
    smooth = points.copy()
    smooth[:, 12:16] = options[np.arange(len(points)), indices].reshape(-1, 4, 2)

    def cost(p):
        return np.square(p[:, 12:16] - original[:, 12:16]).sum((1, 2))

    accept = cost(smooth) < cost(points)
    agreed = np.where(accept[:, None, None], smooth, points)
    return dict(single=original, turn=points, smooth=smooth, agreed=agreed)
