"""The orchestrator's side of the consensus server."""

from __future__ import annotations

from collections.abc import Sequence

from fastmcp import Client

from byzantine_color_consensus.core.schemas import ConsensusResult, Vote

TOOL_NAME = "consensus.aggregate"


class RemoteConsensus:
    """An aggregator reached over MCP. Call it like simple_majority, but with await."""

    def __init__(self, client: Client, timeout: float = 5.0) -> None:
        self._client = client
        self._timeout = timeout

    async def __call__(self, votes: Sequence[Vote]) -> ConsensusResult:
        arguments = {"votes": [vote.model_dump() for vote in votes]}
        result = await self._client.call_tool(TOOL_NAME, arguments, timeout=self._timeout)
        return ConsensusResult.model_validate(result.structured_content)
