"""Robust aggregation of continuous votes (color estimates in CIELAB).

The breakdown point is the share of bad votes an aggregator survives:
the mean has 0 (one absurd vote moves it anywhere), the geometric median and
the trimmed mean resist up to about half of the votes being Byzantine.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Lab = tuple[float, float, float]


def _check(points: Sequence[Lab]) -> None:
    if not points:
        raise ValueError("cannot aggregate an empty list of points")


def mean_lab(points: Sequence[Lab]) -> Lab:
    """Coordinate-wise mean. Not robust: kept as the baseline."""
    _check(points)
    n = len(points)
    return (
        sum(p[0] for p in points) / n,
        sum(p[1] for p in points) / n,
        sum(p[2] for p in points) / n,
    )


def geometric_median_lab(
    points: Sequence[Lab], *, tolerance: float = 1e-7, max_iterations: int = 500
) -> Lab:
    """The point that minimizes the sum of distances to all votes (Weiszfeld's algorithm)."""
    _check(points)
    current = mean_lab(points)
    for _ in range(max_iterations):
        weights = []
        for p in points:
            distance = math.dist(p, current)
            if distance < 1e-12:  # sitting on a vote: that vote is the answer
                return p
            weights.append(1.0 / distance)
        total = sum(weights)
        new = tuple(
            sum(w * p[axis] for w, p in zip(weights, points, strict=True)) / total
            for axis in range(3)
        )
        if math.dist(new, current) < tolerance:
            return new  # type: ignore[return-value]
        current = new  # type: ignore[assignment]
    return current


def trimmed_mean_lab(points: Sequence[Lab], trim: float = 0.2) -> Lab:
    """Coordinate-wise mean after dropping the `trim` share of extremes on each side."""
    _check(points)
    if not 0 <= trim < 0.5:
        raise ValueError("trim must be in [0, 0.5)")
    k = int(len(points) * trim)
    result = []
    for axis in range(3):
        values = sorted(p[axis] for p in points)
        kept = values[k : len(values) - k]
        result.append(sum(kept) / len(kept))
    return (result[0], result[1], result[2])
