"""Majority voting, assuming a trusted orchestrator collects the votes (n >= 2f + 1)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from byzantine_color_consensus.core.schemas import ConsensusResult, Vote


def simple_majority(votes: Sequence[Vote], *, absolute: bool = True) -> ConsensusResult:
    """Aggregate votes by counting.

    Args:
        votes: one vote per agent. Agents that crashed simply do not vote.
        absolute: if True (default), the winner needs more than half of the votes,
            which is what tolerating f Byzantine agents with n >= 2f + 1 relies on.
            If False, a plurality is enough, as long as there is no tie for first place.

    Returns:
        An `agreed` result with the winning choice, or `no_quorum` when there is a
        tie or (in absolute mode) no choice reaches a strict majority.
    """
    if not votes:
        raise ValueError("cannot aggregate an empty list of votes")

    agent_ids = [v.agent_id for v in votes]
    if len(set(agent_ids)) != len(agent_ids):
        raise ValueError("each agent may vote only once per round")

    n = len(votes)
    counts = Counter(v.choice for v in votes)
    ranking = counts.most_common()
    top_choice, top_count = ranking[0]
    tie = len(ranking) > 1 and ranking[1][1] == top_count
    has_quorum = top_count > n / 2 if absolute else not tie

    method = "absolute_majority" if absolute else "plurality"
    scores = {choice: float(count) for choice, count in counts.items()}

    if tie or not has_quorum:
        return ConsensusResult(
            status="no_quorum",
            decision=None,
            support=None,
            n=n,
            dissenters=[],
            method=method,
            weighted_score=scores,
        )

    return ConsensusResult(
        status="agreed",
        decision=top_choice,
        support=top_count,
        n=n,
        dissenters=[v.agent_id for v in votes if v.choice != top_choice],
        method=method,
        weighted_score=scores,
    )
