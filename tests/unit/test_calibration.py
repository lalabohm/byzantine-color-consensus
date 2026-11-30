import asyncio
import json

import pytest

from byzantine_color_consensus.agents.judge import FakeJudge
from byzantine_color_consensus.experiments.calibration import (
    VoteRecord,
    accuracy_table,
    calibrate,
    fit_jnd,
    sample_plan,
    save_calibration,
    slug,
)
from byzantine_color_consensus.faults.byzantine import ByzantineJudge, Strategy
from byzantine_color_consensus.tasks.colors.levels import default_levels

LEVELS = default_levels()


def run(judge, trials, seed=0):
    return asyncio.run(calibrate(judge, LEVELS, trials, seed=seed))


def test_plan_covers_every_level_and_trial():
    plan = sample_plan(LEVELS, 5, seed=0)
    assert len(plan) == 50
    assert [level for level, _, _ in plan[:6]] == [1, 1, 1, 1, 1, 2]


def test_same_seed_same_plan_for_any_judge():
    # This is what lets votes from different models be combined later, trial by trial.
    assert sample_plan(LEVELS, 10, seed=4) == sample_plan(LEVELS, 10, seed=4)
    assert sample_plan(LEVELS, 10, seed=4) != sample_plan(LEVELS, 10, seed=5)


def test_one_record_per_vote():
    records = run(FakeJudge("AG1", seed=0), trials=7)
    assert len(records) == 70
    assert {r.level for r in records} == set(range(1, 11))


@pytest.mark.parametrize("true_jnd", [1.0, 2.0, 5.0])
def test_fit_recovers_the_jnd_of_a_simulated_judge(true_jnd):
    records = run(FakeJudge("AG1", jnd=true_jnd, seed=1), trials=150, seed=2)
    assert fit_jnd(records) == pytest.approx(true_jnd, rel=0.25)


def test_crashed_judge_is_recorded_as_no_vote():
    records = run(ByzantineJudge(FakeJudge("AG1"), Strategy.CRASH), trials=3)
    assert all(r.choice is None and not r.correct for r in records)
    assert accuracy_table(records)[0]["no_vote"] == 3


def test_fit_needs_at_least_one_vote():
    with pytest.raises(ValueError):
        fit_jnd([VoteRecord(1, 0, 70.0, "A", None, 0.1)])


def test_accuracy_table_is_perfect_on_easy_levels():
    table = accuracy_table(run(FakeJudge("AG1", seed=0), trials=20))
    assert table[0]["accuracy"] == 1.0
    assert table[-1]["accuracy"] < 0.9


@pytest.mark.parametrize(
    ("name", "expected"),
    [("qwen3-vl:2b-instruct", "qwen3-vl-2b-instruct"), ("../etc", "etc"), ("", "judge")],
)
def test_model_names_become_safe_folder_names(name, expected):
    assert slug(name) == expected


def test_saved_files_can_be_read_back(tmp_path):
    records = run(FakeJudge("AG1", seed=0), trials=5)
    folder = save_calibration("fake:judge", records, seed=0, out_dir=tmp_path, run_id="cal")
    lines = (folder / "votes.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 50
    assert json.loads(lines[0])["judge"] == "fake:judge"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert summary["votes"] == 50
    assert summary["jnd"] > 0
    assert len(summary["accuracy_by_level"]) == 10
