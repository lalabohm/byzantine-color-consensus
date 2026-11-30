"""A color judge backed by a vision model running in Ollama.

It follows the same `Judge` contract as `FakeJudge`, so the servers, the
orchestrator and the experiments work with it unchanged.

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

from byzantine_color_consensus.agents.judge import JudgeRequest
from byzantine_color_consensus.core.schemas import Vote
from byzantine_color_consensus.tasks.colors.render import render_round

OLLAMA_URL = "http://127.0.0.1:11434"

# The prompt never contains the hex codes: with them, the model could compare
# text instead of looking at the picture, and the experiment would measure nothing.
PROMPT = (
    "The image shows three color squares labelled A, B and ?. "
    "Is the square labelled ? the same color as square A or as square B? "
    'Look only at the colors. Reply with JSON: {"choice": "A"} or {"choice": "B"}.'
)

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"choice": {"type": "string", "enum": ["A", "B"]}},
    "required": ["choice"],
}


def parse_choice(text: str) -> str:
    """Find the A/B answer in the model's reply, ignoring any reasoning around it."""
    for match in reversed(re.findall(r"\{[^{}]*\}", text)):
        try:
            choice = json.loads(match).get("choice")
        except (json.JSONDecodeError, AttributeError):
            continue
        if choice in ("A", "B"):
            return choice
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
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.model = model
        self.temperature = temperature
        self.think = think
        self._rng = random.Random(seed)
        self._client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout)

    def _payload(self, image_png: bytes) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": PROMPT,
                    "images": [base64.b64encode(image_png).decode("ascii")],
                }
            ],
            "stream": False,
            "format": ANSWER_SCHEMA,
            "options": {
                "temperature": self.temperature,
                "seed": self._rng.randrange(2**31),
            },
        }
        if self.think is not None:
            payload["think"] = self.think
        return payload

    async def _post(self, image_png: bytes) -> httpx.Response:
        response = await self._client.post("/api/chat", json=self._payload(image_png))
        if response.status_code == 400 and self.think is not None and "think" in response.text:
            # Models without a reasoning mode reject the `think` field: drop it and retry.
            self.think = None
            response = await self._client.post("/api/chat", json=self._payload(image_png))
        return response

    async def _ask(self, image_png: bytes) -> str:
        try:
            response = await self._post(image_png)
            response.raise_for_status()
            content = response.json()["message"]["content"]
            return parse_choice(content)
        except (httpx.HTTPError, KeyError, ValueError) as error:
            # No answer, a server error (out of GPU memory) or an unusable reply:
            # for the orchestrator all of these mean the vote did not arrive.
            raise TimeoutError(f"{self.agent_id} ({self.model}) gave no vote: {error}") from error

    async def judge(self, request: JudgeRequest) -> Vote:
        image = render_round(request.pair.a, request.pair.b, request.sample_hex)
        return Vote(agent_id=self.agent_id, choice=await self._ask(image))

    async def warm_up(self) -> float:
        """Load the model into the GPU before measuring; return how long it took."""
        start = time.perf_counter()
        image = render_round("#d62828", "#2a9d3f", "#d62828")
        # The point is to load the model, not to get a valid answer.
        with contextlib.suppress(TimeoutError):
            await self._ask(image)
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
        per_call = (time.perf_counter() - start) / trials
        label = f"nível {index + 1:>2}  ΔE00 {pair.delta_e:5.2f}"
        print(f"{label}  acerto {hits}/{trials}  {per_call:.2f} s por chamada")
    await judge.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick test of a vision model as a judge.")
    parser.add_argument("model")
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()
    asyncio.run(_smoke_test(args.model, args.trials))


if __name__ == "__main__":
    main()
