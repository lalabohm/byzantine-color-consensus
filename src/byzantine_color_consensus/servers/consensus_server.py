"""The consensus agent as an MCP server: one tool, `consensus.aggregate`.

The server keeps its own state. With reputation, the weights live in this
process and persist from one round to the next, whoever calls it.

Run it over HTTP:
    uv run python -m byzantine_color_consensus.servers.consensus_server \\
        --aggregation reputation --agents AG1 AG2 AG3 --port 8010
"""

from __future__ import annotations

import argparse

from fastmcp import FastMCP

from byzantine_color_consensus.consensus.reputation import ReputationTracker
from byzantine_color_consensus.consensus.voting import simple_majority
from byzantine_color_consensus.core.schemas import ConsensusResult, Vote
from byzantine_color_consensus.experiments.discrimination import Aggregator

TOOL_NAME = "consensus.aggregate"


def create_consensus_server(aggregate: Aggregator) -> FastMCP:
    server = FastMCP(name="consensus")

    @server.tool(name=TOOL_NAME)
    async def aggregate_votes(votes: list[Vote]) -> ConsensusResult:
        """Aggregate one round of votes into a decision, or no_quorum."""
        return aggregate(votes)

    return server


def build_aggregator(aggregation: str, agents: list[str], beta: float, min_weight: float):
    if aggregation == "reputation":
        if not agents:
            raise ValueError("reputation needs the list of agents")
        return ReputationTracker(agents, beta=beta, min_weight=min_weight)
    if aggregation == "majority":
        return simple_majority
    raise ValueError(f"unknown aggregation: {aggregation}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the consensus agent as an MCP server.")
    parser.add_argument("--aggregation", default="majority", choices=["majority", "reputation"])
    parser.add_argument("--agents", nargs="*", default=[])
    parser.add_argument("--beta", type=float, default=0.6)
    parser.add_argument("--min-weight", type=float, default=0.05)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    aggregate = build_aggregator(args.aggregation, args.agents, args.beta, args.min_weight)
    create_consensus_server(aggregate).run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
