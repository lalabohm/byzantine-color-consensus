"""Model-backed judges behind MCP, with a fake Ollama: no GPU needed."""

import asyncio
import base64
import io
import json
import time

import httpx
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from PIL import Image

from byzantine_color_consensus.agents.judge import JudgeRequest
from byzantine_color_consensus.agents.ollama_judge import OllamaJudge
from byzantine_color_consensus.consensus.voting import simple_majority
from byzantine_color_consensus.experiments.discrimination import run_round
from byzantine_color_consensus.faults.byzantine import ByzantineJudge
from byzantine_color_consensus.orchestrator.client_pool import judge_pool
from byzantine_color_consensus.servers.judge_server import (
    NO_VOTE,
    build_judge,
    create_judge_server,
)
from byzantine_color_consensus.tasks.colors.levels import default_levels
from byzantine_color_consensus.tasks.colors.render import square_boxes

PAIR = default_levels()[0]


def reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})


def fake_ollama(*, sees: bool = True, delay: float = 0.0) -> httpx.AsyncClient:
    """Answers correctly by reading the picture, or always gives an unusable reply."""

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(delay)
        body = json.loads(request.content)
        if len(body["messages"]) == 1:
            return reply("Three squares.")
        if not sees:
            return reply("I cannot tell.")
        png = base64.b64decode(body["messages"][0]["images"][0])
        image = Image.open(io.BytesIO(png)).convert("RGB")
        a, _, sample = (
            image.getpixel(((x0 + x1) // 2, (y0 + y1) // 2)) for x0, y0, x1, y1 in square_boxes()
        )
        return reply("A" if sample == a else "B")

    return httpx.AsyncClient(base_url="http://ollama", transport=httpx.MockTransport(handler))


def model_server(agent_id: str, **fake) -> object:
    judge = OllamaJudge(agent_id, "fake-model", seed=0, client=fake_ollama(**fake))
    return create_judge_server(judge, silent_failures=False)


def call(server, sample, timeout=5.0):
    async def run():
        async with Client(server) as client:
            arguments = {"color_a": PAIR.a, "color_b": PAIR.b, "sample": sample}
            return await client.call_tool("judge_sample", arguments, timeout=timeout)

    return asyncio.run(run())


def test_build_judge_uses_the_model_when_given():
    judge = build_judge("AG1", 2.0, 0, "honest", model="qwen3-vl:2b-instruct")
    assert isinstance(judge, OllamaJudge)
    assert (judge.agent_id, judge.model) == ("AG1", "qwen3-vl:2b-instruct")


def test_byzantine_wraps_the_model_judge():
    judge = build_judge("AG3", 2.0, 0, "stealth", model="gemma3:4b")
    assert isinstance(judge, ByzantineJudge)
    assert isinstance(judge.inner, OllamaJudge)


@pytest.mark.parametrize(("sample", "expected"), [(PAIR.a, "A"), (PAIR.b, "B")])
def test_model_judge_votes_over_mcp(sample, expected):
    result = call(model_server("AG1"), sample)
    assert result.structured_content["choice"] == expected


def test_lost_model_vote_is_reported_at_once():
    # An unusable reply must not cost the round a full timeout.
    start = time.perf_counter()
    with pytest.raises(ToolError, match=NO_VOTE):
        call(model_server("AG2", sees=False), PAIR.a, timeout=30.0)
    assert time.perf_counter() - start < 5.0


def round_over_mcp(targets, sample, timeout=5.0):
    async def run():
        async with judge_pool(targets, timeout=timeout) as judges:
            start = time.perf_counter()
            votes, result = await run_round(judges, JudgeRequest(PAIR, sample), simple_majority)
            return votes, result, time.perf_counter() - start

    return asyncio.run(run())


def test_lost_vote_becomes_a_missing_juror_not_an_error():
    targets = [
        ("AG1", model_server("AG1")),
        ("AG2", model_server("AG2", sees=False)),
        ("AG3", create_judge_server(build_judge("AG3", 2.0, 0, "always_wrong"))),
    ]
    votes, result, _ = round_over_mcp(targets, PAIR.a)
    assert [v.agent_id for v in votes] == ["AG1", "AG3"]
    assert result.status == "no_quorum"  # 1 x 1: the Byzantine used up the margin


def test_two_honest_models_outvote_the_byzantine():
    targets = [
        ("AG1", model_server("AG1")),
        ("AG2", model_server("AG2")),
        ("AG3", create_judge_server(build_judge("AG3", 2.0, 0, "always_wrong"))),
    ]
    _, result, _ = round_over_mcp(targets, PAIR.b)
    assert (result.status, result.decision, result.dissenters) == ("agreed", "B", ["AG3"])


def test_slow_models_are_asked_in_parallel():
    # Two models taking 0.2 s per call (two calls per vote): about 0.4 s in
    # parallel, about 0.8 s one after the other.
    targets = [(f"AG{i}", model_server(f"AG{i}", delay=0.2)) for i in (1, 2)]
    _, _, seconds = round_over_mcp(targets, PAIR.a)
    assert seconds < 0.7
