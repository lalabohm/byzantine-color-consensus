"""Reputation-weighted majority (Weighted Majority Algorithm, Littlestone & Warmuth, 1994).

Every agent starts with weight 1. After each decision, the agents that disagreed
with it have their weight multiplied by beta. An agent whose weight falls below
`min_weight` is quarantined: its votes are no longer counted. The tracker never
sees the right answer: it only knows who disagreed with the group.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

from byzantine_color_consensus.core.schemas import ConsensusResult, Vote


class ReputationTracker:
    """A stateful aggregator: call it with the votes of a round to get a decision."""

    def __init__(
        self, agent_ids: Iterable[str], beta: float = 0.6, min_weight: float = 0.05
    ) -> None:
        if not 0 < beta < 1:
            raise ValueError("beta must be between 0 and 1")
        if not 0 <= min_weight < 1:
            raise ValueError("min_weight must be in [0, 1)")
        self.beta = beta
        self.min_weight = min_weight
        self._weights = {agent_id: 1.0 for agent_id in agent_ids}
        if not self._weights:
            raise ValueError("at least one agent is required")

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    @property
    def quarantined(self) -> set[str]:
        return {a for a, w in self._weights.items() if w < self.min_weight}

    def __call__(self, votes: Sequence[Vote]) -> ConsensusResult:
        if not votes:
            raise ValueError("cannot aggregate an empty list of votes")
        agent_ids = [v.agent_id for v in votes]
        if len(set(agent_ids)) != len(agent_ids):
            raise ValueError("each agent may vote only once per round")
        unknown = set(agent_ids) - self._weights.keys()
        if unknown:
            raise ValueError(f"unknown agents: {sorted(unknown)}")

        counted = [v for v in votes if v.agent_id not in self.quarantined]
        method = f"reputation_weighted(beta={self.beta})"
        if not counted:
            return ConsensusResult(status="no_quorum", decision=None, n=len(votes), method=method)

        scores: dict[str, float] = defaultdict(float)
        for vote in counted:
            scores[vote.choice] += self._weights[vote.agent_id]

        total = sum(scores.values())
        ranking = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        top_choice, top_score = ranking[0]
        tie = len(ranking) > 1 and abs(ranking[1][1] - top_score) < 1e-12
        rounded = {choice: round(score, 6) for choice, score in scores.items()}

        if tie or top_score <= total / 2:
            return ConsensusResult(
                status="no_quorum",
                decision=None,
                n=len(votes),
                method=method,
                weighted_score=rounded,
            )

        dissenters = [v.agent_id for v in votes if v.choice != top_choice]
        for vote in counted:
            if vote.choice != top_choice:
                self._weights[vote.agent_id] *= self.beta

        return ConsensusResult(
            status="agreed",
            decision=top_choice,
            support=sum(1 for v in votes if v.choice == top_choice),
            n=len(votes),
            dissenters=dissenters,
            method=method,
            weighted_score=rounded,
        )
