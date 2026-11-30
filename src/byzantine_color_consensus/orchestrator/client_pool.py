"""The orchestrator's side of MCP: talk to judges that run in other processes.

`RemoteJudge` follows the same `Judge` contract as the local judges, so the
experiment code from phase 1 runs unchanged against remote servers.

Run E1 against judges already listening over HTTP:
    uv run python -m byzantine_color_consensus.orchestrator.client_pool \\
        http://127.0.0.1:8001/mcp http://127.0.0.1:8002/mcp http://127.0.0.1:8003/mcp
"""

from __future__ import annotations

import argparse
import asyncio
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from fastmcp import Client
from fastmcp.exceptions import ToolError
from mcp.shared.exceptions import MCPError

from byzantine_color_consensus.agents.judge import JudgeRequest
from byzantine_color_consensus.core.schemas import Vote
from byzantine_color_consensus.servers.judge_server import NO_VOTE

TOOL_NAME = "judge_sample"


class RemoteJudge:
    """A judge reached over MCP. Identity comes from the connection, not the message."""

    def __init__(self, agent_id: str, client: Client, timeout: float) -> None:
        self.agent_id = agent_id
        self._client = client
        self._timeout = timeout

    async def judge(self, request: JudgeRequest) -> Vote:
        arguments = {
            "color_a": request.pair.a,
            "color_b": request.pair.b,
            "sample": request.sample_hex,
        }
        try:
            result = await self._client.call_tool(TOOL_NAME, arguments, timeout=self._timeout)
        except MCPError as error:
            # No answer in time, or the connection broke: treat it as a crash.
            raise TimeoutError(f"{self.agent_id} did not answer: {error}") from error
        except ToolError as error:
            # The judge said it has no vote (an omission): same outcome as a crash,
            # but detected at once. Any other tool error is a bug and goes up.
            if str(error).startswith(NO_VOTE):
                raise TimeoutError(f"{self.agent_id} gave no vote: {error}") from error
            raise

        vote = Vote.model_validate(result.structured_content)
        # A judge may claim to be someone else; the orchestrator decides who it is.
        return vote.model_copy(update={"agent_id": self.agent_id})


@asynccontextmanager
async def judge_pool(
    targets: Sequence[tuple[str, Any]], *, timeout: float = 5.0
) -> AsyncIterator[list[RemoteJudge]]:
    """Open one MCP connection per judge and close them all at the end.

    Each target is (agent_id, where): `where` is a URL such as
    'http://127.0.0.1:8001/mcp', or a FastMCP server object for in-memory tests.
    """
    async with AsyncExitStack() as stack:
        judges = []
        for agent_id, where in targets:
            client = await stack.enter_async_context(Client(where))
            judges.append(RemoteJudge(agent_id, client, timeout))
        yield judges


async def _run(urls: list[str], trials: int, timeout: float) -> None:
    from byzantine_color_consensus.experiments.discrimination import (
        accuracy_by_level,
        run_experiment,
    )
    from byzantine_color_consensus.tasks.colors.levels import default_levels

    targets = [(f"AG{i + 1}", url) for i, url in enumerate(urls)]
    async with judge_pool(targets, timeout=timeout) as judges:
        start = time.perf_counter()
        results = await run_experiment(judges, default_levels(), trials)
        elapsed = time.perf_counter() - start

    rounds = len(results)
    print(f"{rounds} rodadas em {elapsed:.2f} s ({1000 * elapsed / rounds:.1f} ms por rodada)")
    print(f"{'nível':>5} {'ΔE00':>7} {'consenso':>9}")
    for row in accuracy_by_level(results, honest_ids=set()):
        print(f"{row.level:>5} {row.delta_e:>7.2f} {row.consensus:>9.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E1 against remote MCP judges.")
    parser.add_argument("urls", nargs="+", help="one MCP URL per judge")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--timeout", type=float, default=2.0)
    args = parser.parse_args()
    asyncio.run(_run(args.urls, args.trials, args.timeout))


if __name__ == "__main__":
    main()
