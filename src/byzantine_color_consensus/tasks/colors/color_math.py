"""Color conversions and the CIEDE2000 difference, built on colour-science.

All Lab values use the CIE 1976 L*a*b* space with a D65 white point, which is
what sRGB hex colors are defined against.
"""

from __future__ import annotations

import warnings

import numpy as np

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour

Lab = tuple[float, float, float]

_D65 = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]


def hex_to_lab(hex_color: str) -> Lab:
    """Convert an sRGB hex code ('#rrggbb') to CIELAB (D65)."""
    rgb = colour.notation.HEX_to_RGB(hex_color)
    xyz = colour.sRGB_to_XYZ(rgb)
    lab = colour.XYZ_to_Lab(xyz, illuminant=_D65)
    return (float(lab[0]), float(lab[1]), float(lab[2]))


def lab_to_hex(lab: Lab) -> str:
    """Convert CIELAB (D65) to an sRGB hex code, clipping to the sRGB gamut."""
    xyz = colour.Lab_to_XYZ(np.asarray(lab, dtype=float), illuminant=_D65)
    rgb = np.clip(colour.XYZ_to_sRGB(xyz), 0.0, 1.0)
    # Round to the nearest 8-bit value; colour's RGB_to_HEX truncates, which makes
    # round trips drift by one step (e.g. 78.9992 -> 78 instead of 79).
    channels = np.rint(rgb * 255).astype(int)
    return "#" + "".join(f"{c:02x}" for c in channels)


def delta_e_2000(lab_a: Lab, lab_b: Lab) -> float:
    """CIEDE2000 color difference between two CIELAB colors."""
    value = colour.delta_E(np.asarray(lab_a), np.asarray(lab_b), method="CIE 2000")
    return float(value)


def delta_e_hex(hex_a: str, hex_b: str) -> float:
    """CIEDE2000 color difference between two sRGB hex codes."""
    return delta_e_2000(hex_to_lab(hex_a), hex_to_lab(hex_b))
