"""Run an experiment from its configuration and save everything needed to check it.

Each run gets its own folder, results/<run_id>/, with:
  config.yaml   the exact configuration used
  trials.jsonl  one JSON line per round: votes, decision and the right answer
  summary.json  accuracy per level, timing and totals
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from contextlib import AsyncExitStack
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from fastmcp import Client

from byzantine_color_consensus.consensus.reputation import ReputationTracker
from byzantine_color_consensus.consensus.voting import simple_majority
from byzantine_color_consensus.core.config import ExperimentConfig
from byzantine_color_consensus.experiments.discrimination import (
    Aggregator,
    TrialResult,
    accuracy_by_level,
    build_judges,
    run_experiment,
)
from byzantine_color_consensus.orchestrator.client_pool import judge_pool
from byzantine_color_consensus.orchestrator.consensus_client import RemoteConsensus
from byzantine_color_consensus.tasks.colors.levels import default_levels


def make_aggregator(config: ExperimentConfig) -> Aggregator:
    if config.aggregation == "reputation":
        agent_ids = [f"AG{i + 1}" for i in range(config.judges.n)]
        return ReputationTracker(agent_ids, beta=config.beta, min_weight=config.min_weight)
    return simple_majority


async def run_from_config(config: ExperimentConfig) -> tuple[list[TrialResult], float]:
    """Run the experiment; return the trials and the elapsed time in seconds."""
    if config.transport == "mcp":
        targets = [(f"AG{i + 1}", url) for i, url in enumerate(config.urls)]
        return await run_distributed(config, targets, config.consensus_url)

    judges = build_judges(
        config.judges.n,
        config.judges.n_byzantine,
        config.judges.strategy,
        jnd=config.judges.jnd,
        seed=config.seed,
    )
    start = time.perf_counter()
    results = await run_experiment(
        judges,
        default_levels(),
        config.trials_per_level,
        aggregate=make_aggregator(config),
        seed=config.seed,
    )
    return results, time.perf_counter() - start


async def run_distributed(
    config: ExperimentConfig,
    judge_targets: Sequence[tuple[str, Any]],
    consensus_target: Any | None = None,
) -> tuple[list[TrialResult], float]:
    """Judges over MCP; consensus over MCP too when a consensus target is given.

    Targets are URLs, or FastMCP server objects in tests.
    """
    async with AsyncExitStack() as stack:
        judges = await stack.enter_async_context(
            judge_pool(judge_targets, timeout=config.timeout_s)
        )
        if consensus_target is None:
            aggregate = make_aggregator(config)
        else:
            client = await stack.enter_async_context(Client(consensus_target))
            aggregate = RemoteConsensus(client, timeout=config.timeout_s)

        start = time.perf_counter()
        results = await run_experiment(
            judges,
            default_levels(),
            config.trials_per_level,
            aggregate=aggregate,
            seed=config.seed,
        )
        return results, time.perf_counter() - start


def trial_to_record(trial: TrialResult) -> dict:
    return {
        "level": trial.level,
        "delta_e": round(trial.delta_e, 4),
        "truth": trial.truth,
        "correct": trial.correct,
        "votes": [{"agent_id": v.agent_id, "choice": v.choice} for v in trial.votes],
        "result": trial.result.model_dump(),
    }


def _row_to_json(row) -> dict:
    data = asdict(row)
    if math.isnan(data["honest_agents"]):
        data["honest_agents"] = None  # JSON has no NaN
    return data


def new_run_id(config: ExperimentConfig) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{config.experiment}"


def save_run(
    config: ExperimentConfig,
    results: list[TrialResult],
    elapsed: float,
    out_dir: str | Path = "results",
    run_id: str | None = None,
) -> Path:
    """Write the three files of a run and return its folder."""
    folder = Path(out_dir) / (run_id or new_run_id(config))
    folder.mkdir(parents=True, exist_ok=False)

    with open(folder / "config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config.model_dump(mode="json"), file, sort_keys=False, allow_unicode=True)

    with open(folder / "trials.jsonl", "w", encoding="utf-8") as file:
        for trial in results:
            file.write(json.dumps(trial_to_record(trial), ensure_ascii=False) + "\n")

    table = accuracy_by_level(results, config.honest_ids)
    summary = {
        "experiment": config.experiment,
        "rounds": len(results),
        "elapsed_s": round(elapsed, 3),
        "ms_per_round": round(1000 * elapsed / len(results), 3) if results else None,
        "accuracy_by_level": [_row_to_json(row) for row in table],
    }
    with open(folder / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    return folder
