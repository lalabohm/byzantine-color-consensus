"""Calibration: measure one judge alone on the whole difficulty ladder.

For every level the judge votes `trials` times. The run records every vote, the
accuracy per level and the JND that best explains the votes, i.e. the ΔE00 at
which this judge is right about 82% of the time.

The order of the samples depends only on the seed, so judges calibrated with the
same seed saw exactly the same samples, trial by trial. Their recorded votes can
later be combined into juries without running the models together.

Run it against Ollama:
    uv run python -m byzantine_color_consensus.experiments.calibration qwen3-vl:2b-instruct
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from byzantine_color_consensus.agents.judge import Judge, JudgeRequest, psychometric_p
from byzantine_color_consensus.tasks.colors.levels import default_levels
from byzantine_color_consensus.tasks.colors.stimuli import ColorPair


@dataclass(frozen=True)
class VoteRecord:
    level: int
    trial: int
    delta_e: float
    truth: str
    choice: str | None  # None: the judge gave no vote
    seconds: float

    @property
    def correct(self) -> bool:
        return self.choice == self.truth


def sample_plan(levels: Sequence[ColorPair], trials: int, seed: int) -> list[tuple[int, int, str]]:
    """(level, trial, truth) for every vote. Same seed, same plan, for any judge."""
    rng = random.Random(seed)
    return [
        (level, trial, rng.choice(["A", "B"]))
        for level in range(1, len(levels) + 1)
        for trial in range(trials)
    ]


async def calibrate(
    judge: Judge, levels: Sequence[ColorPair], trials: int, *, seed: int = 0
) -> list[VoteRecord]:
    """Let one judge vote on every planned sample, one vote at a time."""
    records = []
    for level, trial, truth in sample_plan(levels, trials, seed):
        pair = levels[level - 1]
        sample = pair.a if truth == "A" else pair.b
        start = time.perf_counter()
        try:
            choice = (await judge.judge(JudgeRequest(pair, sample))).choice
        except TimeoutError:
            choice = None
        records.append(
            VoteRecord(level, trial, pair.delta_e, truth, choice, time.perf_counter() - start)
        )
    return records


def accuracy_table(records: Sequence[VoteRecord]) -> list[dict]:
    rows = []
    for level in sorted({r.level for r in records}):
        at_level = [r for r in records if r.level == level]
        rows.append(
            {
                "level": level,
                "delta_e": round(at_level[0].delta_e, 4),
                "trials": len(at_level),
                "accuracy": sum(r.correct for r in at_level) / len(at_level),
                "no_vote": sum(r.choice is None for r in at_level),
            }
        )
    return rows


def fit_jnd(records: Sequence[VoteRecord]) -> float:
    """The JND whose psychometric curve makes the recorded votes most likely.

    A grid search over the log-likelihood: simple to read and to check, and
    precise enough for a few hundred votes. Missing votes are left out.
    """
    voted = [r for r in records if r.choice is not None]
    if not voted:
        raise ValueError("no votes to fit")
    best_jnd, best_loglik = 0.0, -math.inf
    for step in range(301):
        jnd = 0.1 * 10 ** (step / 100)  # from 0.1 to 100, evenly spaced on a log scale
        loglik = 0.0
        for record in voted:
            p = min(max(psychometric_p(record.delta_e, jnd), 1e-9), 1 - 1e-9)
            loglik += math.log(p if record.correct else 1 - p)
        if loglik > best_loglik:
            best_jnd, best_loglik = jnd, loglik
    return best_jnd


def slug(name: str) -> str:
    """'qwen3-vl:2b-instruct' -> 'qwen3-vl-2b-instruct', safe for a folder name."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "judge"


def save_calibration(
    name: str,
    records: Sequence[VoteRecord],
    *,
    seed: int,
    out_dir: str | Path = "results",
    run_id: str | None = None,
) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(out_dir) / (run_id or f"{stamp}-calibration-{slug(name)}")
    folder.mkdir(parents=True, exist_ok=False)

    with open(folder / "votes.jsonl", "w", encoding="utf-8") as file:
        for record in records:
            line = {"judge": name, **asdict(record), "correct": record.correct}
            file.write(json.dumps(line, ensure_ascii=False) + "\n")

    voted = [r for r in records if r.choice is not None]
    summary = {
        "judge": name,
        "seed": seed,
        "votes": len(records),
        "no_vote": len(records) - len(voted),
        "mean_seconds_per_vote": round(sum(r.seconds for r in records) / len(records), 3),
        "jnd": round(fit_jnd(records), 3) if voted else None,
        "accuracy_by_level": accuracy_table(records),
    }
    with open(folder / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    return folder


async def _run(model: str, trials: int, seed: int, out: str) -> None:
    from byzantine_color_consensus.agents.ollama_judge import OllamaJudge

    judge = OllamaJudge("AG1", model, timeout=120, seed=seed)
    print(f"aquecendo {model}... {await judge.warm_up():.1f} s")
    levels = default_levels()
    print(f"{len(levels)} níveis × {trials} votos = {len(levels) * trials} votos")
    records = await calibrate(judge, levels, trials, seed=seed)
    await judge.aclose()

    folder = save_calibration(model, records, seed=seed, out_dir=out)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    print(f"{'nível':>5} {'ΔE00':>7} {'acerto':>7} {'sem voto':>9}")
    for row in summary["accuracy_by_level"]:
        line = f"{row['level']:>5} {row['delta_e']:>7.2f} {row['accuracy']:>7.2f}"
        print(f"{line} {row['no_vote']:>9}")
    print(f"JND estimado: {summary['jnd']}  ({summary['mean_seconds_per_vote']} s por voto)")
    print(f"Resultados salvos em {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure one vision model on the ladder.")
    parser.add_argument("model")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    asyncio.run(_run(args.model, args.trials, args.seed, args.out))


if __name__ == "__main__":
    main()
