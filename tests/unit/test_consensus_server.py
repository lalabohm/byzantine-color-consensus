import asyncio

import pytest
from fastmcp import Client

from byzantine_color_consensus.consensus.voting import simple_majority
from byzantine_color_consensus.core.schemas import Vote
from byzantine_color_consensus.experiments.discrimination import build_judges, run_experiment
from byzantine_color_consensus.faults.byzantine import Strategy
from byzantine_color_consensus.orchestrator.client_pool import judge_pool
from byzantine_color_consensus.orchestrator.consensus_client import RemoteConsensus
from byzantine_color_consensus.servers.consensus_server import (
    TOOL_NAME,
    build_aggregator,
    create_consensus_server,
)
from byzantine_color_consensus.servers.judge_server import build_judge, create_judge_server
from byzantine_color_consensus.tasks.colors.levels import default_levels

AGENTS = ["AG1", "AG2", "AG3"]
LEVELS = default_levels()


def votes(*choices):
    return [Vote(agent_id=f"AG{i + 1}", choice=c) for i, c in enumerate(choices)]


def aggregate_remotely(server, *rounds):
    async def run():
        async with Client(server) as client:
            remote = RemoteConsensus(client)
            return [await remote(ballot) for ballot in rounds]

    return asyncio.run(run())


def test_server_offers_the_aggregate_tool():
    async def run():
        async with Client(create_consensus_server(simple_majority)) as client:
            return [tool.name for tool in await client.list_tools()]

    assert asyncio.run(run()) == [TOOL_NAME]


def test_professor_example_over_mcp():
    server = create_consensus_server(simple_majority)
    [result] = aggregate_remotely(server, votes("vermelho", "vermelho", "rosa"))
    assert result.decision == "vermelho"
    assert result.dissenters == ["AG3"]


def test_tie_over_mcp_is_no_quorum():
    [result] = aggregate_remotely(create_consensus_server(simple_majority), votes("A", "B"))
    assert result.status == "no_quorum"


def test_reputation_state_lives_in_the_server():
    tracker = build_aggregator("reputation", AGENTS, beta=0.6, min_weight=0.05)
    server = create_consensus_server(tracker)
    aggregate_remotely(server, *[votes("A", "A", "B")] * 6)
    assert tracker.quarantined == {"AG3"}
    # A later connection still sees the same weights: the state is the server's.
    [result] = aggregate_remotely(server, votes("A", "B", "B"))
    assert result.status == "no_quorum"


def test_full_experiment_with_remote_judges_and_remote_consensus():
    local = asyncio.run(
        run_experiment(build_judges(3, 1, Strategy.ALWAYS_WRONG), LEVELS, 15, seed=2)
    )
    strategies = ["honest", "honest", "always_wrong"]
    judges = [
        (f"AG{i + 1}", create_judge_server(build_judge(f"AG{i + 1}", 2.0, i, s)))
        for i, s in enumerate(strategies)
    ]

    async def remote_run():
        async with (
            judge_pool(judges) as remote_judges,
            Client(create_consensus_server(simple_majority)) as client,
        ):
            return await run_experiment(
                remote_judges, LEVELS, 15, aggregate=RemoteConsensus(client), seed=2
            )

    remote = asyncio.run(remote_run())
    assert [t.result.decision for t in remote] == [t.result.decision for t in local]


def test_build_aggregator_rejects_bad_input():
    with pytest.raises(ValueError):
        build_aggregator("reputation", [], beta=0.6, min_weight=0.05)
    with pytest.raises(ValueError):
        build_aggregator("unanimity", AGENTS, beta=0.6, min_weight=0.05)
