import asyncio

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from mcp.shared.exceptions import MCPError

from byzantine_color_consensus.agents.judge import FakeJudge
from byzantine_color_consensus.core.schemas import Vote
from byzantine_color_consensus.faults.byzantine import ByzantineJudge
from byzantine_color_consensus.servers.judge_server import build_judge, create_judge_server

RED, GREEN = "#d62828", "#2a9d3f"


def call(server, arguments, timeout=None):
    async def run():
        async with Client(server) as client:
            result = await client.call_tool("judge_sample", arguments, timeout=timeout)
            return Vote.model_validate(result.structured_content)

    return asyncio.run(run())


def tool_names(server):
    async def run():
        async with Client(server) as client:
            return [tool.name for tool in await client.list_tools()]

    return asyncio.run(run())


def test_server_offers_exactly_one_tool():
    server = create_judge_server(build_judge("AG1", jnd=2.0, seed=0, strategy="honest"))
    assert tool_names(server) == ["judge_sample"]


@pytest.mark.parametrize(("sample", "expected"), [(RED, "A"), (GREEN, "B")])
def test_honest_judge_answers_over_mcp(sample, expected):
    server = create_judge_server(build_judge("AG1", jnd=2.0, seed=0, strategy="honest"))
    vote = call(server, {"color_a": RED, "color_b": GREEN, "sample": sample})
    assert vote.agent_id == "AG1"
    assert vote.choice == expected


def test_uppercase_hex_is_accepted():
    server = create_judge_server(build_judge("AG1", jnd=2.0, seed=0, strategy="honest"))
    vote = call(server, {"color_a": "#D62828", "color_b": GREEN, "sample": "#D62828"})
    assert vote.choice == "A"


def test_byzantine_judge_lies_over_mcp():
    server = create_judge_server(build_judge("AG3", jnd=2.0, seed=0, strategy="always_wrong"))
    vote = call(server, {"color_a": RED, "color_b": GREEN, "sample": RED})
    assert vote.agent_id == "AG3"
    assert vote.choice == "B"


def test_crashed_judge_stays_silent_until_the_client_times_out():
    server = create_judge_server(build_judge("AG3", jnd=2.0, seed=0, strategy="crash"))
    with pytest.raises(MCPError, match="timed out"):
        call(server, {"color_a": RED, "color_b": GREEN, "sample": RED}, timeout=0.3)


def test_invalid_hex_is_rejected_by_the_server():
    server = create_judge_server(build_judge("AG1", jnd=2.0, seed=0, strategy="honest"))
    with pytest.raises(ToolError):
        call(server, {"color_a": "red", "color_b": GREEN, "sample": RED})


def test_build_judge_wraps_only_byzantine_strategies():
    assert isinstance(build_judge("AG1", 2.0, 0, "honest"), FakeJudge)
    assert isinstance(build_judge("AG3", 2.0, 0, "stealth"), ByzantineJudge)


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        build_judge("AG1", 2.0, 0, "sabotage")
