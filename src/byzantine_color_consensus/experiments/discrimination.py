"""Experiment E1 (simulated): consensus accuracy as the color pair gets harder.

For each level of the difficulty ladder, the orchestrator shows one of the two
colors to every judge at the same time, collects the votes, aggregates them and
checks the decision against the color that was really shown.

Run it with:  uv run python -m byzantine_color_consensus.experiments.discrimination
"""

from __future__ import annotations

import asyncio
import inspect
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from byzantine_color_consensus.agents.judge import FakeJudge, Judge, JudgeRequest
from byzantine_color_consensus.consensus.voting import simple_majority
from byzantine_color_consensus.core.schemas import ConsensusResult, Vote
from byzantine_color_consensus.faults.byzantine import ByzantineJudge, Strategy
from byzantine_color_consensus.tasks.colors.levels import default_levels
from byzantine_color_consensus.tasks.colors.stimuli import ColorPair

Aggregator = Callable[[Sequence[Vote]], ConsensusResult | Awaitable[ConsensusResult]]


@dataclass(frozen=True)
class TrialResult:
    level: int
    delta_e: float
    truth: str
    votes: tuple[Vote, ...]
    result: ConsensusResult

    @property
    def correct(self) -> bool:
        return self.result.decision == self.truth


@dataclass(frozen=True)
class LevelAccuracy:
    level: int
    delta_e: float
    consensus: float
    honest_agents: float


async def run_round(
    judges: Sequence[Judge], request: JudgeRequest, aggregate: Aggregator
) -> tuple[tuple[Vote, ...], ConsensusResult]:
    """Ask every judge in parallel and aggregate the votes that arrive.

    A judge that raises TimeoutError is treated as crashed: it simply does not vote.
    """
    answers = await asyncio.gather(
        *(judge.judge(request) for judge in judges), return_exceptions=True
    )
    votes = []
    for answer in answers:
        if isinstance(answer, TimeoutError):
            continue
        if isinstance(answer, BaseException):
            raise answer
        votes.append(answer)

    if not votes:
        no_votes = ConsensusResult(
            status="no_quorum", decision=None, n=len(judges), method="no_votes"
        )
        return (), no_votes

    result = aggregate(votes)
    if inspect.isawaitable(result):  # a remote aggregator answers over the network
        result = await result
    return tuple(votes), result


async def run_experiment(
    judges: Sequence[Judge],
    levels: Sequence[ColorPair],
    trials_per_level: int,
    *,
    aggregate: Aggregator = simple_majority,
    seed: int = 0,
) -> list[TrialResult]:
    """Run every level `trials_per_level` times, in ladder order (easy to hard)."""
    rng = random.Random(seed)
    results = []
    for index, pair in enumerate(levels):
        for _ in range(trials_per_level):
            truth = rng.choice(["A", "B"])
            sample = pair.a if truth == "A" else pair.b
            votes, result = await run_round(judges, JudgeRequest(pair, sample), aggregate)
            results.append(TrialResult(index + 1, pair.delta_e, truth, votes, result))
    return results


def accuracy_by_level(results: Sequence[TrialResult], honest_ids: set[str]) -> list[LevelAccuracy]:
    """Share of correct decisions per level, for the group and for the honest agents."""
    by_level: dict[int, list[TrialResult]] = {}
    for trial in results:
        by_level.setdefault(trial.level, []).append(trial)

    table = []
    for level, trials in sorted(by_level.items()):
        consensus = sum(t.correct for t in trials) / len(trials)
        honest_votes = [(v, t.truth) for t in trials for v in t.votes if v.agent_id in honest_ids]
        honest = (
            sum(v.choice == truth for v, truth in honest_votes) / len(honest_votes)
            if honest_votes
            else float("nan")
        )
        table.append(LevelAccuracy(level, trials[0].delta_e, consensus, honest))
    return table


def build_judges(
    n: int, n_byzantine: int, strategy: Strategy, *, jnd: float = 2.0, seed: int = 0
) -> list[Judge]:
    """n judges; the last n_byzantine of them are wrapped with the given strategy."""
    if not 0 <= n_byzantine <= n:
        raise ValueError("n_byzantine must be between 0 and n")
    judges: list[Judge] = []
    for i in range(n):
        honest = FakeJudge(f"AG{i + 1}", jnd=jnd, seed=seed + i)
        if i >= n - n_byzantine:
            judges.append(ByzantineJudge(honest, strategy, seed=seed + 100 + i))
        else:
            judges.append(honest)
    return judges


def main() -> None:
    levels = default_levels()
    for n_byzantine in (0, 1):
        judges = build_judges(3, n_byzantine, Strategy.ALWAYS_WRONG)
        honest = {j.agent_id for j in judges if isinstance(j, FakeJudge)}
        results = asyncio.run(run_experiment(judges, levels, trials_per_level=500))
        print(f"\n3 juízes, {n_byzantine} bizantino(s) (always_wrong), 500 rodadas por nível")
        print(f"{'nível':>5} {'ΔE00':>7} {'consenso':>9} {'honesto':>8}")
        for row in accuracy_by_level(results, honest):
            line = f"{row.level:>5} {row.delta_e:>7.2f} {row.consensus:>9.2f}"
            print(f"{line} {row.honest_agents:>8.2f}")


if __name__ == "__main__":
    main()
