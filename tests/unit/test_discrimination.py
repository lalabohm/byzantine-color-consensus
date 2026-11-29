import asyncio

import pytest

from byzantine_color_consensus.agents.judge import FakeJudge, JudgeRequest, psychometric_p
from byzantine_color_consensus.consensus.reputation import ReputationTracker
from byzantine_color_consensus.consensus.voting import simple_majority
from byzantine_color_consensus.experiments.discrimination import (
    accuracy_by_level,
    build_judges,
    run_experiment,
    run_round,
)
from byzantine_color_consensus.faults.byzantine import ByzantineJudge, Strategy
from byzantine_color_consensus.tasks.colors.levels import default_levels
from byzantine_color_consensus.tasks.colors.stimuli import make_pair

LEVELS = default_levels()
PAIR = make_pair("#d62828", "#e8678f", 2.0)


def run(judges, levels, trials, **kwargs):
    return asyncio.run(run_experiment(judges, levels, trials, **kwargs))


def test_crashed_judge_does_not_vote():
    judges = build_judges(3, 1, Strategy.CRASH)
    votes, result = asyncio.run(
        run_round(judges, JudgeRequest(LEVELS[0], LEVELS[0].a), simple_majority)
    )
    assert len(votes) == 2
    assert result.decision == "A"


def test_everyone_crashing_gives_no_quorum():
    judges = build_judges(3, 3, Strategy.CRASH)
    votes, result = asyncio.run(
        run_round(judges, JudgeRequest(LEVELS[0], LEVELS[0].a), simple_majority)
    )
    assert votes == ()
    assert result.status == "no_quorum"


def test_easy_levels_are_always_right():
    results = run(build_judges(3, 0, Strategy.ALWAYS_WRONG), LEVELS[:3], 100)
    assert all(trial.correct for trial in results)


def test_monte_carlo_matches_condorcet():
    # Three honest judges with the same curve: the group should hit p^3 + 3p^2(1-p).
    judges = [FakeJudge(f"AG{i}", jnd=2.0, seed=i) for i in range(1, 4)]
    p = psychometric_p(PAIR.delta_e, jnd=2.0)
    results = run(judges, [PAIR], 4000, seed=11)
    measured = sum(t.correct for t in results) / len(results)
    assert measured == pytest.approx(p**3 + 3 * p**2 * (1 - p), abs=0.03)


def test_one_always_wrong_byzantine_leaves_p_squared():
    honest = [FakeJudge(f"AG{i}", jnd=2.0, seed=i) for i in (1, 2)]
    judges = honest + [ByzantineJudge(FakeJudge("AG3"), Strategy.ALWAYS_WRONG)]
    p = psychometric_p(PAIR.delta_e, jnd=2.0)
    results = run(judges, [PAIR], 4000, seed=12)
    measured = sum(t.correct for t in results) / len(results)
    assert measured == pytest.approx(p**2, abs=0.03)


def test_byzantine_makes_the_group_worse_than_an_honest_agent_on_hard_levels():
    judges = build_judges(3, 1, Strategy.ALWAYS_WRONG)
    honest_ids = {"AG1", "AG2"}
    table = accuracy_by_level(run(judges, LEVELS, 400, seed=5), honest_ids)
    hard = [row for row in table if row.delta_e < 3]
    assert all(row.consensus < row.honest_agents for row in hard)


def test_accuracy_table_has_one_row_per_level_in_order():
    table = accuracy_by_level(run(build_judges(3, 0, Strategy.RANDOM), LEVELS, 20), set())
    assert [row.level for row in table] == list(range(1, 11))


def test_same_seed_reproduces_the_experiment():
    first = run(build_judges(3, 1, Strategy.RANDOM, seed=4), LEVELS, 30, seed=9)
    second = run(build_judges(3, 1, Strategy.RANDOM, seed=4), LEVELS, 30, seed=9)
    assert [t.result.decision for t in first] == [t.result.decision for t in second]


def test_reputation_tracker_plugs_in_as_aggregator():
    judges = build_judges(3, 1, Strategy.ALWAYS_WRONG)
    tracker = ReputationTracker([j.agent_id for j in judges])
    run(judges, LEVELS[:3], 20, aggregate=tracker)
    assert tracker.quarantined == {"AG3"}
    assert tracker.weights["AG1"] == 1.0


def test_reputation_turns_wrong_decisions_into_no_quorum():
    # With majority, a split between the two honest judges lets the Byzantine decide.
    # With reputation, the quarantined Byzantine no longer counts: the split is a tie.
    hard = [LEVELS[7]]  # ΔE00 ~ 2

    def wrong_agreed(aggregate):
        judges = build_judges(3, 1, Strategy.ALWAYS_WRONG)
        warmup = LEVELS[:3] if aggregate is not simple_majority else []
        results = run(judges, warmup + hard, 400, aggregate=aggregate, seed=3)
        on_hard = [t for t in results if t.level == len(warmup) + 1]
        return sum(t.result.status == "agreed" and not t.correct for t in on_hard) / len(on_hard)

    tracker = ReputationTracker(["AG1", "AG2", "AG3"])
    assert wrong_agreed(simple_majority) > 0.2
    assert wrong_agreed(tracker) < 0.1
