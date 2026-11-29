"""Color judges: agents that look at a sample and vote whether it is color A or B.

`FakeJudge` simulates perception without any LLM. Its chance of answering
correctly follows a psychometric curve of the pair's ΔE00: a coin flip when the
colors are identical, close to certain when they are very different.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal, Protocol

from byzantine_color_consensus.core.schemas import Vote
from byzantine_color_consensus.tasks.colors.stimuli import ColorPair

Choice = Literal["A", "B"]


@dataclass(frozen=True)
class JudgeRequest:
    """What a judge receives: the two options and the sample actually shown."""

    pair: ColorPair
    sample_hex: str

    @property
    def correct_choice(self) -> Choice:
        if self.sample_hex == self.pair.a:
            return "A"
        if self.sample_hex == self.pair.b:
            return "B"
        raise ValueError("the sample must be one of the pair's two colors")


class Judge(Protocol):
    """Anything that can vote on a JudgeRequest: fake, LLM-backed or Byzantine."""

    agent_id: str

    async def judge(self, request: JudgeRequest) -> Vote: ...


def psychometric_p(delta_e: float, jnd: float, slope: float = 1.6) -> float:
    """Probability of a correct answer for a pair with this ΔE00.

    Equals 0.5 (chance) at ΔE00 = 0, about 0.82 at ΔE00 = jnd, and tends to 1.
    """
    if jnd <= 0:
        raise ValueError("jnd must be positive")
    if delta_e <= 0:
        return 0.5
    return 0.5 + 0.5 * (1 - math.exp(-((delta_e / jnd) ** slope)))


def other(choice: Choice) -> Choice:
    return "B" if choice == "A" else "A"


class FakeJudge:
    """An honest judge that answers correctly with probability psychometric_p."""

    def __init__(self, agent_id: str, jnd: float = 2.0, seed: int | None = None) -> None:
        self.agent_id = agent_id
        self.jnd = jnd
        self._rng = random.Random(seed)

    async def judge(self, request: JudgeRequest) -> Vote:
        p = psychometric_p(request.pair.delta_e, self.jnd)
        correct = request.correct_choice
        choice = correct if self._rng.random() < p else other(correct)
        return Vote(agent_id=self.agent_id, choice=choice, confidence=round(p, 3))
