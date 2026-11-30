import asyncio
import json
import re

import pytest

from byzantine_color_consensus.cli import main
from byzantine_color_consensus.core.config import ExperimentConfig
from byzantine_color_consensus.experiments.replay import load_run, panel_data, render_panel
from byzantine_color_consensus.experiments.runner import run_from_config, save_run


def saved_run(tmp_path, name, **fields):
    config = ExperimentConfig(
        experiment=name,
        trials_per_level=10,
        judges={"n": 3, "n_byzantine": 1, "strategy": "always_wrong"},
        **fields,
    )
    results, elapsed = asyncio.run(run_from_config(config))
    return save_run(config, results, elapsed, out_dir=tmp_path, run_id=name)


@pytest.fixture
def majority(tmp_path):
    return saved_run(tmp_path, "maj")


@pytest.fixture
def reputation(tmp_path):
    return saved_run(tmp_path, "rep", aggregation="reputation")


def embedded(page):
    found = re.search(r"const DATA = (.*?);\n", page, re.S)
    return json.loads(found.group(1).replace("<\\/", "</"))


def test_one_entry_per_round_with_a_vote_slot_per_judge(majority):
    run = load_run(majority)
    assert len(run["rounds"]) == 100
    assert all(len(r["votes"]) == 3 for r in run["rounds"])
    assert run["honest"] == ["AG1", "AG2"]


def test_majority_runs_have_no_quarantine(majority):
    assert all(r["quarantined"] == [] for r in load_run(majority)["rounds"])


def test_reputation_replay_finds_the_quarantine(reputation):
    rounds = load_run(reputation)["rounds"]
    assert rounds[0]["quarantined"] == []  # nobody starts in quarantine
    assert rounds[-1]["quarantined"] == ["AG3"]


def test_a_replay_that_disagrees_with_the_run_is_refused(reputation):
    lines = (reputation / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["result"]["decision"] = "B" if first["result"]["decision"] == "A" else "A"
    lines[0] = json.dumps(first)
    (reputation / "trials.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="round 1"):
        load_run(reputation)


def test_panel_holds_the_ten_levels_and_both_runs(majority, reputation):
    data = panel_data([majority, reputation], labels=["qwen3-vl", "minicpm", "bizantino"])
    assert len(data["levels"]) == 10
    assert [r["aggregation"] for r in data["runs"]] == ["majority", "reputation"]
    assert data["labels"] == ["qwen3-vl", "minicpm", "bizantino"]


def test_wrong_number_of_labels_is_rejected(majority):
    with pytest.raises(ValueError, match="one label per judge"):
        panel_data([majority], labels=["só um"])


def test_page_is_self_contained_and_carries_the_data(majority):
    page = render_panel(panel_data([majority]))
    assert "/*__REPLAY_DATA__*/" not in page
    assert "<script src" not in page and "<link" not in page  # opens offline
    assert len(embedded(page)["runs"][0]["rounds"]) == 100


def test_text_cannot_close_the_script_early(majority):
    page = render_panel(panel_data([majority], labels=["</script><b>x", "AG2", "AG3"]))
    assert page.count("</script>") == 1
    assert embedded(page)["labels"][0] == "</script><b>x"


def test_cli_writes_the_panel_into_the_run_folder(majority, capsys):
    main(["replay", str(majority)])
    assert (majority / "replay.html").exists()
    assert "replay.html" in capsys.readouterr().out
