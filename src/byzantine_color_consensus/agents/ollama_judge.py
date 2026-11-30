"""A color judge backed by a vision model running in Ollama.

It follows the same `Judge` contract as `FakeJudge`, so the servers, the
orchestrator and the experiments work with it unchanged.

Each vote is a two-turn conversation: the model first describes the three
squares, then says which one matches. Small models perceive the colors well but
answer a bare multiple-choice question with a strong bias toward the first
option; describing first removes most of that bias.

The judge also swaps A and B at random in every picture (counterbalancing). A
model that still leans toward one letter then makes errors that are random and
independent from the other judges, instead of all judges failing together.

Try it against a running Ollama:
    uv run python -m byzantine_color_consensus.agents.ollama_judge qwen3-vl:2b-instruct
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import random
import re
import time

import httpx

from byzantine_color_consensus.agents.judge import JudgeRequest, other
from byzantine_color_consensus.core.schemas import Vote
from byzantine_color_consensus.tasks.colors.render import render_round

OLLAMA_URL = "http://127.0.0.1:11434"

# The prompts never contain the hex codes: with them, the model could compare
# text instead of looking at the picture, and the experiment would measure nothing.
DESCRIBE_PROMPT = "Describe the color of each of the three squares, labelled A, B and ?."
DECIDE_PROMPT = "So, is square ? the same color as square A or as square B? Answer with one letter."


def parse_letter(text: str) -> str:
    """Find the final A/B answer in a reply, ignoring any reasoning before it."""
    for pattern in (r"ANSWER:\s*([AB])\b", r'"choice"\s*:\s*"([AB])"', r"\b([AB])\b"):
        found = re.findall(pattern, text)
        if found:
            return found[-1]
    raise ValueError(f"no A/B answer in the model's reply: {text[:120]!r}")


class OllamaJudge:
    """An honest judge that asks a vision model to compare the colors."""

    def __init__(
        self,
        agent_id: str,
        model: str,
        *,
        base_url: str = OLLAMA_URL,
        timeout: float = 30.0,
        temperature: float = 0.7,
        seed: int | None = None,
        think: bool | None = False,
        counterbalance: bool = True,
        describe_tokens: int = 120,
        decide_tokens: int = 16,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.model = model
        self.temperature = temperature
        self.think = think
        self.counterbalance = counterbalance
        self.describe_tokens = describe_tokens
        self.decide_tokens = decide_tokens
        self._rng = random.Random(seed)
        self._client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout)

    def _payload(self, messages: list[dict], max_tokens: int) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "seed": self._rng.randrange(2**31),
                "num_predict": max_tokens,
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        return payload

    async def _chat(self, messages: list[dict], max_tokens: int) -> str:
        response = await self._client.post("/api/chat", json=self._payload(messages, max_tokens))
        if response.status_code == 400 and self.think is not None and "think" in response.text:
            # Models without a reasoning mode reject the `think` field: drop it and retry.
            self.think = None
            response = await self._client.post(
                "/api/chat", json=self._payload(messages, max_tokens)
            )
        response.raise_for_status()
        return response.json()["message"]["content"]

    async def _ask(self, image_png: bytes) -> str:
        """Describe, then decide. Return the letter as labelled in the picture."""
        first = {
            "role": "user",
            "content": DESCRIBE_PROMPT,
            "images": [base64.b64encode(image_png).decode("ascii")],
        }
        try:
            description = await self._chat([first], self.describe_tokens)
            decision = await self._chat(
                [
                    first,
                    {"role": "assistant", "content": description},
                    {"role": "user", "content": DECIDE_PROMPT},
                ],
                self.decide_tokens,
            )
            return parse_letter(decision)
        except (httpx.HTTPError, KeyError, ValueError, json.JSONDecodeError) as error:
            # No answer, a server error (out of GPU memory) or an unusable reply:
            # for the orchestrator all of these mean the vote did not arrive.
            raise TimeoutError(f"{self.agent_id} ({self.model}) gave no vote: {error}") from error

    async def judge(self, request: JudgeRequest) -> Vote:
        pair = request.pair
        swapped = self.counterbalance and self._rng.random() < 0.5
        left, middle = (pair.b, pair.a) if swapped else (pair.a, pair.b)
        letter = await self._ask(render_round(left, middle, request.sample_hex))
        choice = other(letter) if swapped else letter
        return Vote(agent_id=self.agent_id, choice=choice)

    async def warm_up(self) -> float:
        """Load the model into the GPU before measuring; return how long it took."""
        start = time.perf_counter()
        # The point is to load the model, not to get a valid answer.
        with contextlib.suppress(TimeoutError):
            await self._ask(render_round("#d62828", "#2a9d3f", "#d62828"))
        return time.perf_counter() - start

    async def aclose(self) -> None:
        await self._client.aclose()


async def _smoke_test(model: str, trials: int) -> None:
    from byzantine_color_consensus.tasks.colors.levels import default_levels

    judge = OllamaJudge("AG1", model, timeout=120, seed=0)
    print(f"aquecendo {model}... {await judge.warm_up():.1f} s")
    levels = default_levels()
    rng = random.Random(0)
    for index in (0, 4, 7, 9):
        pair = levels[index]
        hits, start = 0, time.perf_counter()
        for _ in range(trials):
            truth = rng.choice(["A", "B"])
            sample = pair.a if truth == "A" else pair.b
            try:
                vote = await judge.judge(JudgeRequest(pair, sample))
                hits += vote.choice == truth
            except TimeoutError as error:
                print(f"  sem voto: {error}")
        per_vote = (time.perf_counter() - start) / trials
        label = f"nível {index + 1:>2}  ΔE00 {pair.delta_e:5.2f}"
        print(f"{label}  acerto {hits}/{trials}  {per_vote:.2f} s por voto")
    await judge.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick test of a vision model as a judge.")
    parser.add_argument("model")
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()
    asyncio.run(_smoke_test(args.model, args.trials))


if __name__ == "__main__":
    main()
