import asyncio

import pytest

from byzantine_color_consensus.agents.judge import FakeJudge, JudgeRequest
from byzantine_color_consensus.faults.byzantine import ByzantineJudge, Strategy
from byzantine_color_consensus.tasks.colors.levels import default_levels

EASY = default_levels()[0]  # vermelho x verde, ΔE00 ~ 70
HARD = default_levels()[-1]  # ΔE00 ~ 0.6


def vote(judge, pair, shown="A"):
    sample = pair.a if shown == "A" else pair.b
    return asyncio.run(judge.judge(JudgeRequest(pair, sample)))


def honest():
    return FakeJudge("AG3", jnd=2.0, seed=0)


def test_wrapper_keeps_the_agent_identity():
    assert ByzantineJudge(honest(), Strategy.ALWAYS_WRONG).agent_id == "AG3"


@pytest.mark.parametrize("pair", [EASY, HARD])
@pytest.mark.parametrize("shown", ["A", "B"])
def test_always_wrong_never_picks_the_shown_color(pair, shown):
    judge = ByzantineJudge(honest(), Strategy.ALWAYS_WRONG)
    assert vote(judge, pair, shown).choice != shown


def test_random_is_about_half_right():
    judge = ByzantineJudge(honest(), Strategy.RANDOM, seed=3)
    hits = sum(vote(judge, EASY).choice == "A" for _ in range(2000))
    assert hits / 2000 == pytest.approx(0.5, abs=0.04)


def test_stealth_is_honest_on_easy_pairs():
    judge = ByzantineJudge(honest(), Strategy.STEALTH)
    assert all(vote(judge, EASY, "A").choice == "A" for _ in range(50))


def test_stealth_lies_on_hard_pairs():
    judge = ByzantineJudge(honest(), Strategy.STEALTH)
    assert all(vote(judge, HARD, "A").choice == "B" for _ in range(50))


def test_crash_raises_timeout():
    judge = ByzantineJudge(honest(), Strategy.CRASH)
    with pytest.raises(TimeoutError):
        vote(judge, EASY)


def test_strategy_accepts_its_text_name():
    assert ByzantineJudge(honest(), "always_wrong").strategy is Strategy.ALWAYS_WRONG
