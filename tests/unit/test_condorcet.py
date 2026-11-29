"""Checks that simple_majority reproduces the Condorcet jury theorem exactly.

Instead of sampling, we enumerate every possible combination of honest votes,
weight each one by its probability, and run the real voting function on it.
"""

from itertools import product

import pytest

from byzantine_color_consensus.consensus.voting import simple_majority
from byzantine_color_consensus.core.schemas import Vote


def majority_accuracy(p: float, n_honest: int, n_byzantine: int = 0) -> float:
    """Probability that the majority picks the right answer ("A").

    Honest agents vote "A" with probability p, independently.
    Byzantine agents always vote "B" (the wrong answer).
    A tie or a missing majority counts as a failure.
    """
    total = 0.0
    for outcome in product([True, False], repeat=n_honest):
        probability = 1.0
        for correct in outcome:
            probability *= p if correct else (1 - p)

        ballot = [
            Vote(agent_id=f"H{i}", choice="A" if correct else "B")
            for i, correct in enumerate(outcome)
        ]
        ballot += [Vote(agent_id=f"Z{i}", choice="B") for i in range(n_byzantine)]

        result = simple_majority(ballot)
        if result.decision == "A":
            total += probability
    return total


@pytest.mark.parametrize("p", [0.55, 0.6, 0.8, 0.95])
def test_three_honest_agents_match_the_formula(p):
    expected = p**3 + 3 * p**2 * (1 - p)
    assert majority_accuracy(p, n_honest=3) == pytest.approx(expected)


@pytest.mark.parametrize("p", [0.55, 0.6, 0.8, 0.95])
def test_majority_beats_a_single_agent_when_p_above_half(p):
    assert majority_accuracy(p, n_honest=3) > p


@pytest.mark.parametrize("p", [0.3, 0.4, 0.45])
def test_majority_is_worse_than_a_single_agent_when_p_below_half(p):
    assert majority_accuracy(p, n_honest=3) < p


def test_more_honest_agents_help_when_p_above_half():
    p = 0.7
    accuracies = [majority_accuracy(p, n_honest=n) for n in (1, 3, 5, 7)]
    assert accuracies == sorted(accuracies)


@pytest.mark.parametrize("p", [0.55, 0.8, 0.95])
def test_one_byzantine_among_three_leaves_only_p_squared(p):
    # 2 honest + 1 always-wrong Byzantine: the group is right only if both honest agents are.
    assert majority_accuracy(p, n_honest=2, n_byzantine=1) == pytest.approx(p**2)


def test_one_byzantine_makes_the_group_worse_than_one_honest_agent():
    p = 0.8
    assert majority_accuracy(p, n_honest=2, n_byzantine=1) < p  # 0.64 < 0.80
