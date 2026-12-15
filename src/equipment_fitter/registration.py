"""Resolve integer-angle ties in rasterized sprite registration."""

from collections import defaultdict


def signed(angle):
    return (angle + 180) % 360 - 180


def rotation_plateaus(poses):
    """Rank circular runs of optimal (x, y, angle) poses, without averaging distinct peaks."""
    groups = defaultdict(set)
    for x, y, angle in poses:
        groups[x, y].add(signed(angle))
    if not groups:
        raise ValueError("No matching poses")

    peaks = []
    for (x, y), angles in groups.items():
        starts = [a for a in angles if signed(a - 1) not in angles]
        if not starts:  # Every angle is equally good.
            starts = [-180]
        for start in starts:
            length = 1
            while length < 360 and signed(start + length) in angles:
                length += 1
            centers = [signed(start + i) for i in ((length - 1) // 2, length // 2)]
            angle = min(centers, key=lambda a: (abs(a), a))
            peaks.append({"pose": [x, y, angle], "start": start, "count": length})

    def order(peak):
        x, y, a = peak["pose"]
        return -peak["count"], x * x + y * y, abs(a), a, x, y

    return sorted(peaks, key=order)
