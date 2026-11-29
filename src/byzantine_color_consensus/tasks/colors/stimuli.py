"""Generate color pairs with a chosen perceptual difference (ΔE00).

A pair is made by walking in a straight line through CIELAB, from a base color
toward a target color, and stopping where the CIEDE2000 difference from the base
reaches the requested value. The walk uses binary search, which assumes ΔE00
keeps growing as we move away from the base. That holds for the short segments
used here, and the tests check every generated pair.
"""

from __future__ import annotations

from dataclasses import dataclass

from byzantine_color_consensus.tasks.colors.color_math import (
    delta_e_2000,
    delta_e_hex,
    hex_to_lab,
    lab_to_hex,
)


@dataclass(frozen=True)
class ColorPair:
    """Two colors to tell apart. `delta_e` is measured after rounding to hex."""

    a: str
    b: str
    name_a: str
    name_b: str
    target_delta_e: float | None
    delta_e: float


def make_pair(
    base_hex: str,
    toward_hex: str,
    target_delta_e: float,
    *,
    name_a: str = "base",
    name_b: str = "variant",
    iterations: int = 40,
) -> ColorPair:
    """Return a pair (base, variant) whose ΔE00 is as close as possible to the target.

    The variant lies on the CIELAB segment from `base_hex` to `toward_hex`.

    Raises:
        ValueError: if the target is not positive, or is larger than the ΔE00
            between the two endpoints (the segment cannot reach it).
    """
    if target_delta_e <= 0:
        raise ValueError("target_delta_e must be positive")

    start = hex_to_lab(base_hex)
    end = hex_to_lab(toward_hex)
    max_delta = delta_e_2000(start, end)
    if target_delta_e > max_delta:
        raise ValueError(
            f"target ΔE00 {target_delta_e} is beyond the segment's maximum of {max_delta:.2f}"
        )

    def point(t: float) -> tuple[float, float, float]:
        return (
            start[0] + (end[0] - start[0]) * t,
            start[1] + (end[1] - start[1]) * t,
            start[2] + (end[2] - start[2]) * t,
        )

    low, high = 0.0, 1.0
    for _ in range(iterations):
        mid = (low + high) / 2
        if delta_e_2000(start, point(mid)) < target_delta_e:
            low = mid
        else:
            high = mid

    variant = lab_to_hex(point(high))
    base = base_hex.lower()
    return ColorPair(
        a=base,
        b=variant,
        name_a=name_a,
        name_b=name_b,
        target_delta_e=target_delta_e,
        delta_e=delta_e_hex(base, variant),
    )
