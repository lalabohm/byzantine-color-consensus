import asyncio
import json

import pytest
import yaml

from byzantine_color_consensus.cli import main
from byzantine_color_consensus.core.config import ExperimentConfig, load_config
from byzantine_color_consensus.experiments.runner import run_from_config, save_run

SMALL = {
    "experiment": "e1_test",
    "seed": 3,
    "trials_per_level": 20,
    "judges": {"n": 3, "n_byzantine": 1, "strategy": "always_wrong"},
}


def run_and_save(tmp_path, **overrides):
    config = ExperimentConfig(**{**SMALL, **overrides})
    results, elapsed = asyncio.run(run_from_config(config))
    return config, results, save_run(config, results, elapsed, out_dir=tmp_path, run_id="run")


def test_a_run_writes_three_files(tmp_path):
    _, _, folder = run_and_save(tmp_path)
    assert sorted(p.name for p in folder.iterdir()) == [
        "config.yaml",
        "summary.json",
        "trials.jsonl",
    ]


def test_one_json_line_per_round(tmp_path):
    _, results, folder = run_and_save(tmp_path)
    lines = (folder / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(results) == 10 * 20
    first = json.loads(lines[0])
    assert {"level", "delta_e", "truth", "correct", "votes", "result"} <= first.keys()
    assert first["result"]["status"] in {"agreed", "no_quorum"}


def test_saved_config_reruns_to_the_same_decisions(tmp_path):
    _, results, folder = run_and_save(tmp_path)
    again, _ = asyncio.run(run_from_config(load_config(folder / "config.yaml")))
    assert [t.result.decision for t in again] == [t.result.decision for t in results]


def test_summary_has_accuracy_for_every_level(tmp_path):
    _, _, folder = run_and_save(tmp_path)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert summary["rounds"] == 200
    assert [row["level"] for row in summary["accuracy_by_level"]] == list(range(1, 11))
    assert summary["accuracy_by_level"][0]["consensus"] == 1.0


def test_summary_is_strict_json_even_without_honest_judges(tmp_path):
    _, _, folder = run_and_save(tmp_path, judges={"n": 3, "n_byzantine": 3, "strategy": "random"})
    text = (folder / "summary.json").read_text(encoding="utf-8")
    assert "NaN" not in text
    assert json.loads(text)["accuracy_by_level"][0]["honest_agents"] is None


def test_reputation_config_uses_the_tracker(tmp_path):
    _, results, _ = run_and_save(tmp_path, aggregation="reputation")
    assert results[-1].result.method.startswith("reputation_weighted")


def test_existing_run_folder_is_never_overwritten(tmp_path):
    run_and_save(tmp_path)
    with pytest.raises(FileExistsError):
        run_and_save(tmp_path)


def test_cli_run_and_report(tmp_path, capsys):
    config_file = tmp_path / "e1.yaml"
    config_file.write_text(yaml.safe_dump(SMALL), encoding="utf-8")

    main(["run", str(config_file), "--out", str(tmp_path / "results")])
    output = capsys.readouterr().out
    assert "e1_test: 200 rodadas" in output

    run_dir = next((tmp_path / "results").iterdir())
    main(["report", str(run_dir)])
    assert "nível" in capsys.readouterr().out
