import pytest

from byzantine_color_consensus.consensus.robust import (
    geometric_median_lab,
    mean_lab,
    trimmed_mean_lab,
)
from byzantine_color_consensus.tasks.colors.color_math import delta_e_2000, hex_to_lab

TRUE = hex_to_lab("#d62828")
HONEST = [
    (TRUE[0] + 1.0, TRUE[1] - 1.0, TRUE[2] + 0.5),
    (TRUE[0] - 0.8, TRUE[1] + 0.6, TRUE[2] - 1.0),
    (TRUE[0] + 0.3, TRUE[1] + 1.2, TRUE[2] + 0.2),
]
ABSURD = (95.0, -80.0, 90.0)  # a bright green-yellow, far from the red


def error(point):
    return delta_e_2000(point, TRUE)


def test_mean_of_honest_votes_is_close():
    assert error(mean_lab(HONEST)) < 2


def test_one_absurd_vote_breaks_the_mean():
    assert error(mean_lab(HONEST[:2] + [ABSURD])) > 20


def test_geometric_median_survives_one_absurd_vote_in_three():
    assert error(geometric_median_lab(HONEST[:2] + [ABSURD])) < 5


def test_geometric_median_survives_two_absurd_votes_in_five():
    points = HONEST + [ABSURD, ABSURD]
    assert error(geometric_median_lab(points)) < 5


def test_geometric_median_breaks_when_liars_are_the_majority():
    points = HONEST[:2] + [ABSURD, ABSURD, ABSURD]
    assert error(geometric_median_lab(points)) > 20


def test_trimmed_mean_survives_one_absurd_vote_in_five():
    points = HONEST + [HONEST[0], ABSURD]
    assert error(trimmed_mean_lab(points, trim=0.2)) < 5


def test_geometric_median_of_identical_points_is_that_point():
    assert geometric_median_lab([TRUE, TRUE, TRUE]) == pytest.approx(TRUE)


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        geometric_median_lab([])


@pytest.mark.parametrize("trim", [-0.1, 0.5])
def test_trim_must_be_below_half(trim):
    with pytest.raises(ValueError):
        trimmed_mean_lab(HONEST, trim=trim)
