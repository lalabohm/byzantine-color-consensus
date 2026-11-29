import pytest

from byzantine_color_consensus.core.schemas import ColorSample
from byzantine_color_consensus.tasks.colors.color_math import delta_e_hex
from byzantine_color_consensus.tasks.colors.levels import BASE_HEX, default_levels
from byzantine_color_consensus.tasks.colors.stimuli import make_pair

RED = "#d62828"
PINK = "#e8678f"


@pytest.mark.parametrize("target", [1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0])
def test_pair_hits_the_target_delta_e(target):
    pair = make_pair(RED, PINK, target)
    assert pair.delta_e == pytest.approx(target, abs=0.3)


def test_small_targets_stay_close_despite_hex_rounding():
    # Below ΔE00 ≈ 1 the 8-bit hex grid is coarse, so we only ask for a loose match.
    pair = make_pair(RED, PINK, 0.6)
    assert 0.2 < pair.delta_e < 1.0


def test_reported_delta_e_matches_the_rounded_hex_colors():
    pair = make_pair(RED, PINK, 3.0)
    assert pair.delta_e == pytest.approx(delta_e_hex(pair.a, pair.b), abs=1e-9)


def test_variant_moves_toward_the_target_color():
    pair = make_pair(RED, PINK, 5.0)
    assert delta_e_hex(pair.b, PINK) < delta_e_hex(pair.a, PINK)


def test_base_color_is_kept_as_a():
    assert make_pair("#D62828", PINK, 2.0).a == RED


@pytest.mark.parametrize("target", [0.0, -1.0])
def test_non_positive_target_is_rejected(target):
    with pytest.raises(ValueError):
        make_pair(RED, PINK, target)


def test_target_beyond_the_segment_is_rejected():
    with pytest.raises(ValueError):
        make_pair(RED, PINK, 50.0)  # red and pink are only ~23 apart


def test_default_ladder_has_ten_levels():
    assert len(default_levels()) == 10


def test_default_ladder_goes_from_easy_to_hard():
    deltas = [pair.delta_e for pair in default_levels()]
    assert deltas == sorted(deltas, reverse=True)
    assert len(set(deltas)) == len(deltas)


def test_default_ladder_spans_easy_to_imperceptible():
    levels = default_levels()
    assert levels[0].delta_e > 60  # vermelho x verde
    assert levels[-1].delta_e < 1  # below the perception threshold


def test_every_level_uses_the_base_red_and_valid_hex():
    for pair in default_levels():
        assert pair.a == BASE_HEX
        ColorSample(hex=pair.b)  # raises if the hex is malformed
