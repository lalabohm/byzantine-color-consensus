"""Byzantine faults, applied by wrapping an honest judge.

The wrapper keeps the honest judge's identity, so the only difference between an
honest and a Byzantine agent is the injected fault. In the simulation the
Byzantine agent knows the right answer: that is the worst case, an adversary who
lies on purpose instead of by accident.
"""

from __future__ import annotations

import random
from enum import StrEnum

from byzantine_color_consensus.agents.judge import Judge, JudgeRequest, other
from byzantine_color_consensus.core.schemas import Vote


class Strategy(StrEnum):
    ALWAYS_WRONG = "always_wrong"  # votes for the wrong color every time
    RANDOM = "random"  # flips a coin
    STEALTH = "stealth"  # honest on easy pairs, lies on hard ones
    CRASH = "crash"  # never answers (crash fault)


class ByzantineJudge:
    """Wraps a judge and makes it misbehave according to a strategy."""

    def __init__(
        self,
        inner: Judge,
        strategy: Strategy,
        *,
        stealth_threshold: float = 8.0,
        seed: int | None = None,
    ) -> None:
        self.inner = inner
        self.agent_id = inner.agent_id
        self.strategy = Strategy(strategy)
        self.stealth_threshold = stealth_threshold
        self._rng = random.Random(seed)

    async def judge(self, request: JudgeRequest) -> Vote:
        correct = request.correct_choice

        if self.strategy is Strategy.CRASH:
            raise TimeoutError(f"{self.agent_id} did not answer")

        if self.strategy is Strategy.ALWAYS_WRONG:
            return Vote(agent_id=self.agent_id, choice=other(correct))

        if self.strategy is Strategy.RANDOM:
            return Vote(agent_id=self.agent_id, choice=self._rng.choice(["A", "B"]))

        # STEALTH: behave honestly while the pair is easy, to keep a good reputation.
        if request.pair.delta_e > self.stealth_threshold:
            return await self.inner.judge(request)
        return Vote(agent_id=self.agent_id, choice=other(correct))
