"""The default difficulty ladder: 10 color pairs, from easy to nearly imperceptible."""

from __future__ import annotations

from byzantine_color_consensus.tasks.colors.color_math import delta_e_hex
from byzantine_color_consensus.tasks.colors.stimuli import ColorPair, make_pair

BASE_HEX = "#d62828"
BASE_NAME = "vermelho"

# Easy levels: the base red against clearly different named colors.
NAMED_COLORS: tuple[tuple[str, str], ...] = (
    ("verde", "#2a9d3f"),
    ("azul", "#1f4fd1"),
    ("laranja", "#f0801e"),
    ("rosa", "#e8678f"),
    ("carmim", "#b8203f"),
)

# Hard levels: shades of the base red generated toward pink, at these ΔE00 targets.
GENERATED_TOWARD_HEX = "#e8678f"
GENERATED_TARGETS: tuple[float, ...] = (5.0, 3.0, 2.0, 1.2, 0.6)


def default_levels() -> list[ColorPair]:
    """Return the 10 default pairs, sorted from easiest (largest ΔE00) to hardest."""
    named = [
        ColorPair(
            a=BASE_HEX,
            b=hex_color,
            name_a=BASE_NAME,
            name_b=name,
            target_delta_e=None,
            delta_e=delta_e_hex(BASE_HEX, hex_color),
        )
        for name, hex_color in NAMED_COLORS
    ]
    generated = [
        make_pair(
            BASE_HEX,
            GENERATED_TOWARD_HEX,
            target,
            name_a=BASE_NAME,
            name_b=f"vermelho próximo (ΔE00 ≈ {target})",
        )
        for target in GENERATED_TARGETS
    ]
    return sorted(named + generated, key=lambda pair: pair.delta_e, reverse=True)
