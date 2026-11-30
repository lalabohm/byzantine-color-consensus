"""Juries built from recorded votes: consensus with real models, offline.

Calibration runs with the same seed show every judge the same samples, trial by
trial. Their recorded votes can therefore be combined into juries after the
fact, without loading several models in the GPU at once. Byzantine jurors need
no model: they know the right answer and act on their strategy.

For each level the analysis reports the observed accuracy of the jury and the
accuracy the Condorcet formula predicts if the jurors' errors were independent.
A jury that does worse than predicted has jurors who fail together.

Run it on calibration folders:
    uv run python -m byzantine_color_consensus.experiments.juries results/*calibration*
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from byzantine_color_consensus.consensus.reputation import ReputationTracker
from byzantine_color_consensus.consensus.voting import simple_majority
from byzantine_color_consensus.core.schemas import ConsensusResult, Vote

Key = tuple[int, int]  # (level, trial)
BYZANTINE = {"always_wrong", "random", "stealth"}
STEALTH_THRESHOLD = 8.0


@dataclass(frozen=True)
class Sample:
    level: int
    trial: int
    delta_e: float
    truth: str


@dataclass(frozen=True)
class Recorded:
    """The votes of one calibrated judge, indexed by (level, trial)."""

    name: str
    votes: dict[Key, str | None]


def load_calibration(folder: str | Path) -> tuple[Recorded, dict[Key, Sample]]:
    """Read votes.jsonl from a calibration folder."""
    votes: dict[Key, str | None] = {}
    samples: dict[Key, Sample] = {}
    name = None
    with open(Path(folder) / "votes.jsonl", encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            name = row["judge"]
            key = (row["level"], row["trial"])
            votes[key] = row["choice"]
            samples[key] = Sample(row["level"], row["trial"], row["delta_e"], row["truth"])
    if name is None:
        raise ValueError(f"no votes in {folder}")
    return Recorded(name, votes), samples


def load_many(folders: Sequence[str | Path]) -> tuple[list[Recorded], list[Sample]]:
    """Load several calibrations and check that they saw the same samples."""
    judges, plan = [], None
    for folder in folders:
        judge, samples = load_calibration(folder)
        if plan is None:
            plan = samples
        elif samples != plan:
            raise ValueError(
                f"{judge.name} saw different samples: calibrate every judge with the same seed"
            )
        judges.append(judge)
    if plan is None:
        raise ValueError("give at least one calibration folder")
    return judges, sorted(plan.values(), key=lambda s: (s.level, s.trial))


def byzantine_vote(strategy: str, sample: Sample, rng: random.Random) -> str:
    wrong = "B" if sample.truth == "A" else "A"
    if strategy == "always_wrong":
        return wrong
    if strategy == "random":
        return rng.choice(["A", "B"])
    if strategy == "stealth":
        return sample.truth if sample.delta_e > STEALTH_THRESHOLD else wrong
    raise ValueError(f"unknown Byzantine strategy: {strategy}")


@dataclass(frozen=True)
class JuryRound:
    sample: Sample
    votes: tuple[Vote, ...]
    result: ConsensusResult

    @property
    def correct(self) -> bool:
        return self.result.decision == self.sample.truth

    @property
    def wrong_agreed(self) -> bool:
        return self.result.status == "agreed" and not self.correct


Aggregator = Callable[[Sequence[Vote]], ConsensusResult]


def run_jury(
    members: Sequence[Recorded | str],
    plan: Sequence[Sample],
    *,
    aggregate: Aggregator = simple_majority,
    seed: int = 0,
) -> list[JuryRound]:
    """Replay the plan with a jury of recorded judges and Byzantine strategies.

    Members are named AG1, AG2, ... in order. A recorded judge that gave no vote
    on a sample simply does not vote in that round, as a crashed agent.
    """
    rng = random.Random(seed)
    rounds = []
    for sample in plan:
        votes = []
        for index, member in enumerate(members):
            agent = f"AG{index + 1}"
            if isinstance(member, str):
                votes.append(Vote(agent_id=agent, choice=byzantine_vote(member, sample, rng)))
                continue
            choice = member.votes.get((sample.level, sample.trial))
            if choice is not None:
                votes.append(Vote(agent_id=agent, choice=choice))
        if votes:
            result = aggregate(votes)
        else:
            result = ConsensusResult(
                status="no_quorum", decision=None, n=len(members), method="no_votes"
            )
        rounds.append(JuryRound(sample, tuple(votes), result))
    return rounds


def independent_majority(accuracies: Sequence[float]) -> float:
    """Condorcet: chance that a strict majority is right if errors are independent."""
    total = 0.0
    for outcome in product([True, False], repeat=len(accuracies)):
        probability = 1.0
        for right, p in zip(outcome, accuracies, strict=True):
            probability *= p if right else 1 - p
        if sum(outcome) > len(accuracies) / 2:
            total += probability
    return total


def accuracy_of(judge: Recorded, plan: Sequence[Sample], level: int) -> float:
    """Share of correct votes among the votes this judge gave at a level."""
    given = [
        (judge.votes[(s.level, s.trial)], s.truth)
        for s in plan
        if s.level == level and judge.votes.get((s.level, s.trial)) is not None
    ]
    return sum(choice == truth for choice, truth in given) / len(given) if given else 0.5


def jury_table(
    members: Sequence[Recorded | str], plan: Sequence[Sample], rounds: Sequence[JuryRound]
) -> list[dict]:
    """Per level: observed accuracy, Condorcet prediction and wrong-but-agreed rate."""
    rows = []
    for level in sorted({s.level for s in plan}):
        at_level = [r for r in rounds if r.sample.level == level]
        honest = [accuracy_of(m, plan, level) for m in members if isinstance(m, Recorded)]
        # An always-wrong Byzantine is a juror who is right with probability 0.
        jurors = [
            accuracy_of(m, plan, level)
            if isinstance(m, Recorded)
            else (0.0 if m == "always_wrong" else 0.5)
            for m in members
            if isinstance(m, Recorded) or m in {"always_wrong", "random"}
        ]
        rows.append(
            {
                "level": level,
                "delta_e": at_level[0].sample.delta_e,
                "observed": sum(r.correct for r in at_level) / len(at_level),
                "predicted": independent_majority(jurors),
                "best_honest": max(honest) if honest else None,
                "wrong_agreed": sum(r.wrong_agreed for r in at_level) / len(at_level),
            }
        )
    return rows


def _print(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    print(
        f"{'nível':>5} {'ΔE00':>6} {'júri':>6} {'previsto':>9} {'melhor':>7} {'erro c/ acordo':>15}"
    )
    for row in rows:
        best = "–" if row["best_honest"] is None else f"{row['best_honest']:.2f}"
        print(
            f"{row['level']:>5} {row['delta_e']:>6.2f} {row['observed']:>6.2f}"
            f" {row['predicted']:>9.2f} {best:>7} {row['wrong_agreed']:>15.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Juries from recorded calibration votes.")
    parser.add_argument("folders", nargs="+", help="calibration folders (same seed)")
    args = parser.parse_args()

    judges, plan = load_many(args.folders)
    names = ", ".join(j.name for j in judges)
    print(f"{len(judges)} juízes gravados ({names}), {len(plan)} amostras")

    if len(judges) >= 3:
        trio = judges[:3]
        _print("3 honestos, maioria", jury_table(trio, plan, run_jury(trio, plan)))
    if len(judges) >= 2:
        jury = [judges[0], judges[1], "always_wrong"]
        _print(
            f"2 honestos ({judges[0].name}, {judges[1].name}) + 1 bizantino, maioria",
            jury_table(jury, plan, run_jury(jury, plan)),
        )
        tracker = ReputationTracker(["AG1", "AG2", "AG3"])
        _print(
            "2 honestos + 1 bizantino, reputação com quarentena",
            jury_table(jury, plan, run_jury(jury, plan, aggregate=tracker)),
        )


if __name__ == "__main__":
    main()
