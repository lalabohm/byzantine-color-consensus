import asyncio

import pytest

from byzantine_color_consensus.agents.judge import FakeJudge
from byzantine_color_consensus.consensus.reputation import ReputationTracker
from byzantine_color_consensus.experiments.calibration import calibrate, save_calibration
from byzantine_color_consensus.experiments.juries import (
    independent_majority,
    jury_table,
    load_many,
    run_jury,
)
from byzantine_color_consensus.tasks.colors.levels import default_levels

LEVELS = default_levels()


def record(tmp_path, name, judge, trials=60, seed=0):
    records = asyncio.run(calibrate(judge, LEVELS, trials, seed=seed))
    return save_calibration(name, records, seed=seed, out_dir=tmp_path, run_id=name)


@pytest.fixture
def three(tmp_path):
    folders = [record(tmp_path, f"m{i}", FakeJudge("AG1", jnd=2.0, seed=10 + i)) for i in range(3)]
    return load_many(folders)


def test_loading_keeps_one_vote_per_sample(three):
    judges, plan = three
    assert len(judges) == 3
    assert len(plan) == 600
    assert all(len(j.votes) == 600 for j in judges)


def test_calibrations_with_different_seeds_cannot_be_combined(tmp_path):
    a = record(tmp_path, "a", FakeJudge("AG1"), trials=5, seed=0)
    b = record(tmp_path, "b", FakeJudge("AG1"), trials=5, seed=1)
    with pytest.raises(ValueError, match="same seed"):
        load_many([a, b])


def test_independent_honest_jury_matches_condorcet(three):
    # Simulated judges err independently, so the jury should hit the prediction.
    judges, plan = three
    table = jury_table(judges, plan, run_jury(judges, plan))
    for row in table:
        assert row["observed"] == pytest.approx(row["predicted"], abs=0.1)


def test_one_byzantine_leaves_the_product_of_the_honest_accuracies(three):
    judges, plan = three
    jury = [judges[0], judges[1], "always_wrong"]
    for row in jury_table(jury, plan, run_jury(jury, plan)):
        assert row["observed"] == pytest.approx(row["predicted"], abs=0.1)


def test_byzantine_jury_is_worse_than_the_best_honest_on_hard_levels(three):
    judges, plan = three
    jury = [judges[0], judges[1], "always_wrong"]
    hard = [r for r in jury_table(jury, plan, run_jury(jury, plan)) if r["delta_e"] < 3]
    assert all(row["observed"] < row["best_honest"] for row in hard)


def test_reputation_replaces_wrong_decisions_with_no_quorum(three):
    judges, plan = three
    jury = [judges[0], judges[1], "always_wrong"]
    majority = jury_table(jury, plan, run_jury(jury, plan))
    tracker = ReputationTracker(["AG1", "AG2", "AG3"])
    reputation = jury_table(jury, plan, run_jury(jury, plan, aggregate=tracker))
    assert tracker.quarantined == {"AG3"}
    hard = [i for i, row in enumerate(majority) if row["delta_e"] < 3]
    assert all(reputation[i]["wrong_agreed"] < majority[i]["wrong_agreed"] for i in hard)


def test_missing_votes_mean_the_juror_does_not_vote(three):
    judges, plan = three
    first = judges[0]
    first.votes[(plan[0].level, plan[0].trial)] = None
    rounds = run_jury(judges, plan)
    assert [v.agent_id for v in rounds[0].votes] == ["AG2", "AG3"]


def test_a_jury_of_only_missing_votes_is_no_quorum(three):
    judges, plan = three
    for judge in judges:
        judge.votes[(plan[0].level, plan[0].trial)] = None
    assert run_jury(judges, plan)[0].result.status == "no_quorum"


@pytest.mark.parametrize("strategy", ["always_wrong", "random", "stealth"])
def test_byzantine_strategies_need_no_model(three, strategy):
    judges, plan = three
    rounds = run_jury([judges[0], judges[1], strategy], plan)
    assert len(rounds) == len(plan)


def test_unknown_strategy_is_rejected(three):
    judges, plan = three
    with pytest.raises(ValueError):
        run_jury([judges[0], "sabotage"], plan)


@pytest.mark.parametrize(
    ("accuracies", "expected"),
    [([0.8, 0.8, 0.8], 0.896), ([0.8, 0.8, 0.0], 0.64), ([1.0, 0.5, 0.5], 0.75)],
)
def test_condorcet_formula(accuracies, expected):
    assert independent_majority(accuracies) == pytest.approx(expected)
