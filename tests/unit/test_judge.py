import asyncio
import math

import pytest

from byzantine_color_consensus.agents.judge import FakeJudge, JudgeRequest, psychometric_p
from byzantine_color_consensus.tasks.colors.stimuli import make_pair

PAIR = make_pair("#d62828", "#e8678f", 2.0)


def accuracy(judge: FakeJudge, pair, trials: int) -> float:
    async def run() -> float:
        hits = 0
        for i in range(trials):
            sample = pair.a if i % 2 == 0 else pair.b
            request = JudgeRequest(pair, sample)
            vote = await judge.judge(request)
            hits += vote.choice == request.correct_choice
        return hits / trials

    return asyncio.run(run())


def test_identical_colors_are_a_coin_flip():
    assert psychometric_p(0.0, jnd=2.0) == 0.5


def test_at_the_jnd_the_judge_is_right_about_82_percent():
    assert psychometric_p(2.0, jnd=2.0) == pytest.approx(0.5 + 0.5 * (1 - math.exp(-1)))


def test_probability_grows_with_delta_e():
    values = [psychometric_p(d, jnd=2.0) for d in (0.5, 1, 2, 4, 8, 16)]
    assert values == sorted(values)
    assert values[-1] > 0.999


def test_jnd_must_be_positive():
    with pytest.raises(ValueError):
        psychometric_p(1.0, jnd=0)


def test_correct_choice_follows_the_sample():
    assert JudgeRequest(PAIR, PAIR.a).correct_choice == "A"
    assert JudgeRequest(PAIR, PAIR.b).correct_choice == "B"


def test_sample_outside_the_pair_is_rejected():
    with pytest.raises(ValueError):
        JudgeRequest(PAIR, "#000000").correct_choice  # noqa: B018


def test_measured_accuracy_matches_the_curve():
    judge = FakeJudge("AG1", jnd=2.0, seed=1)
    expected = psychometric_p(PAIR.delta_e, jnd=2.0)
    assert accuracy(judge, PAIR, trials=4000) == pytest.approx(expected, abs=0.03)


def test_same_seed_gives_the_same_votes():
    first = accuracy(FakeJudge("AG1", seed=7), PAIR, trials=200)
    second = accuracy(FakeJudge("AG1", seed=7), PAIR, trials=200)
    assert first == second


def test_vote_carries_the_agent_id_and_confidence():
    vote = asyncio.run(FakeJudge("AG2", seed=0).judge(JudgeRequest(PAIR, PAIR.a)))
    assert vote.agent_id == "AG2"
    assert 0.5 <= vote.confidence <= 1.0
