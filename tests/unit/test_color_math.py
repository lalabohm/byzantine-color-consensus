import pytest

from byzantine_color_consensus.tasks.colors.color_math import (
    delta_e_2000,
    delta_e_hex,
    hex_to_lab,
    lab_to_hex,
)

# Selected pairs from Sharma, Wu & Dalal (2005), "The CIEDE2000 color-difference
# formula: implementation notes, supplementary test data, and mathematical observations".
SHARMA_PAIRS = [
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
]


@pytest.mark.parametrize(("lab_a", "lab_b", "expected"), SHARMA_PAIRS)
def test_ciede2000_matches_sharma_reference(lab_a, lab_b, expected):
    assert delta_e_2000(lab_a, lab_b) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(("lab_a", "lab_b", "expected"), SHARMA_PAIRS)
def test_ciede2000_is_symmetric(lab_a, lab_b, expected):
    assert delta_e_2000(lab_a, lab_b) == pytest.approx(delta_e_2000(lab_b, lab_a), abs=1e-4)


def test_identical_colors_have_zero_difference():
    assert delta_e_hex("#d62828", "#d62828") == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("hex_color", ["#d62828", "#1f4fd1", "#2a9d3f", "#ffffff", "#000000"])
def test_hex_lab_round_trip(hex_color):
    assert lab_to_hex(hex_to_lab(hex_color)) == hex_color


def test_white_is_lightness_100():
    lightness, a, b = hex_to_lab("#ffffff")
    assert lightness == pytest.approx(100.0, abs=0.01)
    assert abs(a) < 0.01 and abs(b) < 0.01


def test_easy_pair_is_far_and_hard_pair_is_near():
    assert delta_e_hex("#d62828", "#2a9d3f") > 50  # vermelho x verde
    assert delta_e_hex("#d62828", "#d72a2b") < 1.5  # dois vermelhos quase iguais
