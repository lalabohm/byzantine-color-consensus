import pytest
from pydantic import ValidationError

from byzantine_color_consensus.core.config import ExperimentConfig, load_config
from byzantine_color_consensus.faults.byzantine import Strategy


def test_defaults_describe_a_small_honest_run():
    config = ExperimentConfig()
    assert config.judges.n == 3
    assert config.judges.n_byzantine == 0
    assert config.aggregation == "majority"
    assert config.transport == "local"


def test_honest_ids_are_the_first_judges():
    config = ExperimentConfig(judges={"n": 5, "n_byzantine": 2})
    assert config.honest_ids == {"AG1", "AG2", "AG3"}


def test_strategy_is_read_from_text():
    config = ExperimentConfig(judges={"n_byzantine": 1, "strategy": "stealth"})
    assert config.judges.strategy is Strategy.STEALTH


def test_more_byzantine_than_judges_is_rejected():
    with pytest.raises(ValidationError):
        ExperimentConfig(judges={"n": 3, "n_byzantine": 4})


def test_mcp_needs_one_url_per_judge():
    with pytest.raises(ValidationError):
        ExperimentConfig(transport="mcp", urls=["http://127.0.0.1:8001/mcp"])


def test_urls_are_rejected_for_local_runs():
    with pytest.raises(ValidationError):
        ExperimentConfig(urls=["http://127.0.0.1:8001/mcp"])


def test_consensus_url_needs_the_mcp_transport():
    with pytest.raises(ValidationError):
        ExperimentConfig(consensus_url="http://127.0.0.1:8010/mcp")


def test_unknown_fields_are_rejected():
    # A typo such as "trial_per_level" must not be silently ignored.
    with pytest.raises(ValidationError):
        ExperimentConfig(trial_per_level=10)


@pytest.mark.parametrize("name", ["E1", "e1 majority", "../etc"])
def test_experiment_name_is_safe_for_folder_names(name):
    with pytest.raises(ValidationError):
        ExperimentConfig(experiment=name)


@pytest.mark.parametrize(
    "file",
    [
        "configs/e1_majority.yaml",
        "configs/e1_reputation.yaml",
        "configs/e1_distributed.yaml",
        "configs/e1_full_distributed.yaml",
        "configs/e1_live.yaml",
        "configs/e1_live_reputation.yaml",
    ],
)
def test_shipped_configs_are_valid(file):
    assert load_config(file).experiment.startswith("e1_")
