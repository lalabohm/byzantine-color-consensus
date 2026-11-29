"""A color judge exposed as an MCP server.

Each judge runs as its own process and offers one tool, `judge`, that receives
the two colors of a pair and the sample shown, and returns a vote. The
orchestrator talks to it only through MCP messages.

Run one judge over HTTP:
    uv run python -m byzantine_color_consensus.servers.judge_server --agent-id AG1 --port 8001
"""

from __future__ import annotations

import argparse
import asyncio

from fastmcp import FastMCP

from byzantine_color_consensus.agents.judge import FakeJudge, Judge, JudgeRequest
from byzantine_color_consensus.core.schemas import ColorSample, Vote
from byzantine_color_consensus.faults.byzantine import ByzantineJudge, Strategy
from byzantine_color_consensus.tasks.colors.color_math import delta_e_hex
from byzantine_color_consensus.tasks.colors.stimuli import ColorPair


def create_judge_server(judge: Judge) -> FastMCP:
    """Wrap any Judge (fake, Byzantine or, later, LLM-backed) in an MCP server."""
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
        except TimeoutError:
            # In a real process a crash is silence: never answer, and let the
            # orchestrator's timeout notice it.
            await asyncio.Event().wait()
            raise

    return server


def build_judge(agent_id: str, jnd: float, seed: int, strategy: str) -> Judge:
    honest = FakeJudge(agent_id, jnd=jnd, seed=seed)
    if strategy == "honest":
        return honest
    return ByzantineJudge(honest, Strategy(strategy), seed=seed + 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a color judge as an MCP server.")
    parser.add_argument("--agent-id", required=True)
    parser.add_argument("--jnd", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--strategy", default="honest", choices=["honest", *[s.value for s in Strategy]]
    )
    parser.add_argument("--transport", default="http", choices=["http", "stdio"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    server = create_judge_server(build_judge(args.agent_id, args.jnd, args.seed, args.strategy))
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
