"""A color judge exposed as an MCP server.

Each judge runs as its own process and offers one tool, `judge_sample`, that
receives the two colors of a pair and the sample shown, and returns a vote. The
orchestrator talks to it only through MCP messages.

The judge behind the tool is either simulated (FakeJudge) or a vision model in
Ollama (--model). Either can be wrapped with a Byzantine strategy.

Run one simulated judge over HTTP:
    uv run python -m byzantine_color_consensus.servers.judge_server --agent-id AG1 --port 8001

Run one judge backed by a model:
    uv run python -m byzantine_color_consensus.servers.judge_server \\
        --agent-id AG1 --port 8001 --model qwen3-vl:2b-instruct
"""

from __future__ import annotations

import argparse
import asyncio

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from byzantine_color_consensus.agents.judge import FakeJudge, Judge, JudgeRequest
from byzantine_color_consensus.agents.ollama_judge import OLLAMA_URL, OllamaJudge
from byzantine_color_consensus.core.schemas import ColorSample, Vote
from byzantine_color_consensus.faults.byzantine import ByzantineJudge, Strategy
from byzantine_color_consensus.tasks.colors.color_math import delta_e_hex
from byzantine_color_consensus.tasks.colors.stimuli import ColorPair

# Part of the protocol: an error that starts with this text means "no vote"
# (an omission), not a bug such as an invalid color.
NO_VOTE = "NO_VOTE"


def create_judge_server(judge: Judge, *, silent_failures: bool = True) -> FastMCP:
    """Wrap any Judge (fake, Byzantine or model-backed) in an MCP server.

    When the judge cannot vote, `silent_failures` decides what the client sees:
    True  -> nothing at all, until its timeout fires (a crash fault);
    False -> an error right away (an omission the client detects at once).
    A model that gives an unusable reply should fail fast, so that one lost
    vote does not cost the whole round a full timeout.
    """
    server = FastMCP(name=f"judge-{judge.agent_id}")

    @server.tool
    async def judge_sample(color_a: str, color_b: str, sample: str) -> Vote:
        """Say whether `sample` is color A or color B. Colors are '#rrggbb' hex codes."""
        a = ColorSample(hex=color_a).hex
        b = ColorSample(hex=color_b).hex
        shown = ColorSample(hex=sample).hex
        pair = ColorPair(
            a=a, b=b, name_a="A", name_b="B", target_delta_e=None, delta_e=delta_e_hex(a, b)
        )
        try:
            return await judge.judge(JudgeRequest(pair, shown))
        except TimeoutError as error:
            if not silent_failures:
                raise ToolError(f"{NO_VOTE}: {judge.agent_id}: {error}") from error
            # In a real process a crash is silence: never answer, and let the
            # orchestrator's timeout notice it.
            await asyncio.Event().wait()
            raise

    return server


def build_judge(
    agent_id: str,
    jnd: float,
    seed: int,
    strategy: str,
    *,
    model: str | None = None,
    base_url: str = OLLAMA_URL,
    timeout: float = 60.0,
) -> Judge:
    """The honest judge (simulated, or a model if given), wrapped if Byzantine."""
    if model is None:
        honest: Judge = FakeJudge(agent_id, jnd=jnd, seed=seed)
    else:
        honest = OllamaJudge(agent_id, model, base_url=base_url, timeout=timeout, seed=seed)
    if strategy == "honest":
        return honest
    return ByzantineJudge(honest, Strategy(strategy), seed=seed + 100)


async def warm_up(model: str, base_url: str = OLLAMA_URL) -> float:
    """Load the model into the GPU before the server starts taking rounds."""
    judge = OllamaJudge("warm-up", model, base_url=base_url, timeout=300.0)
    try:
        return await judge.warm_up()
    finally:
        await judge.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a color judge as an MCP server.")
    parser.add_argument("--agent-id", required=True)
    parser.add_argument("--jnd", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--strategy", default="honest", choices=["honest", *[s.value for s in Strategy]]
    )
    parser.add_argument("--model", help="Ollama vision model; without it the judge is simulated")
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds per model call")
    parser.add_argument("--transport", default="http", choices=["http", "stdio"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    if args.model is not None:
        seconds = asyncio.run(warm_up(args.model, args.ollama_url))
        print(f"{args.agent_id}: {args.model} carregado em {seconds:.1f} s")

    judge = build_judge(
        args.agent_id,
        args.jnd,
        args.seed,
        args.strategy,
        model=args.model,
        base_url=args.ollama_url,
        timeout=args.timeout,
    )
    # A crash stays silent; a model's lost vote is reported at once.
    silent = args.model is None or args.strategy == "crash"
    server = create_judge_server(judge, silent_failures=silent)
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
