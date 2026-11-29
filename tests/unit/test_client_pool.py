import asyncio

import pytest

from byzantine_color_consensus.agents.judge import FakeJudge, JudgeRequest
from byzantine_color_consensus.consensus.voting import simple_majority
from byzantine_color_consensus.experiments.discrimination import (
    build_judges,
    run_experiment,
    run_round,
)
from byzantine_color_consensus.faults.byzantine import Strategy
from byzantine_color_consensus.orchestrator.client_pool import judge_pool
from byzantine_color_consensus.servers.judge_server import build_judge, create_judge_server
from byzantine_color_consensus.tasks.colors.levels import default_levels
from byzantine_color_consensus.tasks.colors.stimuli import ColorPair

LEVELS = default_levels()


def servers(*strategies):
    """In-memory MCP servers, one per strategy, named AG1, AG2, ..."""
    return [
        (f"AG{i + 1}", create_judge_server(build_judge(f"AG{i + 1}", 2.0, i, strategy)))
        for i, strategy in enumerate(strategies)
    ]


def round_over_mcp(targets, request, timeout=2.0):
    async def run():
        async with judge_pool(targets, timeout=timeout) as judges:
            return await run_round(judges, request, simple_majority)

    return asyncio.run(run())


def test_remote_judges_vote_through_mcp():
    votes, result = round_over_mcp(
        servers("honest", "honest", "honest"), JudgeRequest(LEVELS[0], LEVELS[0].a)
    )
    assert [v.agent_id for v in votes] == ["AG1", "AG2", "AG3"]
    assert result.decision == "A"


def test_silent_judge_becomes_a_crash_and_the_round_goes_on():
    votes, result = round_over_mcp(
        servers("honest", "honest", "crash"), JudgeRequest(LEVELS[0], LEVELS[0].a), timeout=0.3
    )
    assert [v.agent_id for v in votes] == ["AG1", "AG2"]
    assert result.decision == "A"


def test_judges_are_called_in_parallel():
    # Two silent judges and a 0.5 s timeout: in parallel the round takes ~0.5 s,
    # one after the other it would take ~1 s.
    targets = servers("honest", "crash", "crash")

    async def run():
        async with judge_pool(targets, timeout=0.5) as judges:
            start = asyncio.get_running_loop().time()
            await run_round(judges, JudgeRequest(LEVELS[0], LEVELS[0].a), simple_majority)
            return asyncio.get_running_loop().time() - start

    assert asyncio.run(run()) < 0.9


def test_identity_comes_from_the_connection_not_the_message():
    # This server's judge says it is AG1, but the orchestrator connected to it as AG3.
    impostor = create_judge_server(FakeJudge("AG1", seed=0))
    votes, _ = round_over_mcp([("AG3", impostor)], JudgeRequest(LEVELS[0], LEVELS[0].a))
    assert votes[0].agent_id == "AG3"


def test_distributed_run_matches_the_local_simulation():
    # Same judges and seeds: running over MCP must give exactly the same decisions.
    local = asyncio.run(
        run_experiment(build_judges(3, 1, Strategy.ALWAYS_WRONG), LEVELS, 20, seed=7)
    )

    async def remote_run():
        targets = servers("honest", "honest", "always_wrong")
        async with judge_pool(targets) as judges:
            return await run_experiment(judges, LEVELS, 20, seed=7)

    remote = asyncio.run(remote_run())
    assert [t.result.decision for t in remote] == [t.result.decision for t in local]


def test_tool_errors_are_not_mistaken_for_crashes():
    # A malformed request is a bug, not a crash: it must surface, not be ignored.
    bad_pair = ColorPair(
        a="red", b="#2a9d3f", name_a="A", name_b="B", target_delta_e=None, delta_e=1
    )
    with pytest.raises(Exception, match="invalid hex"):
        round_over_mcp(servers("honest"), JudgeRequest(bad_pair, "red"))
