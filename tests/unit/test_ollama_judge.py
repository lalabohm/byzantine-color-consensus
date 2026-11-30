import asyncio
import base64
import io
import json

import httpx
import pytest
from PIL import Image

from byzantine_color_consensus.agents.judge import JudgeRequest
from byzantine_color_consensus.agents.ollama_judge import (
    DECIDE_PROMPT,
    DESCRIBE_PROMPT,
    OllamaJudge,
    parse_letter,
)
from byzantine_color_consensus.tasks.colors.levels import default_levels
from byzantine_color_consensus.tasks.colors.render import square_boxes

PAIR = default_levels()[0]  # vermelho x verde


def reply(content: str, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json={"message": {"role": "assistant", "content": content}})


def client_for(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url="http://ollama", transport=httpx.MockTransport(handler))


def scripted(answer: str | None, seen: list | None = None, status: int = 200):
    """A fake Ollama that describes anything and then gives `answer` (None: never answers)."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        if answer is None:
            raise httpx.ReadTimeout("no answer", request=request)
        if len(body["messages"]) == 1:
            return reply("A is red, B is green, ? is red.", status)
        return reply(answer, status)

    return client_for(handler)


def sighted(request: httpx.Request) -> httpx.Response:
    """A fake Ollama that really looks at the picture and always answers correctly."""
    body = json.loads(request.content)
    if len(body["messages"]) == 1:
        return reply("I see three squares.")
    png = base64.b64decode(body["messages"][0]["images"][0])
    image = Image.open(io.BytesIO(png)).convert("RGB")
    a, b, sample = (
        image.getpixel(((x0 + x1) // 2, (y0 + y1) // 2)) for x0, y0, x1, y1 in square_boxes()
    )
    return reply("A" if sample == a else "B")


def vote(judge, sample=None):
    return asyncio.run(judge.judge(JudgeRequest(PAIR, sample or PAIR.a)))


def test_each_vote_is_a_two_turn_conversation():
    seen = []
    vote(OllamaJudge("AG1", "qwen3-vl:2b-instruct", client=scripted("A", seen)))
    describe, decide = seen
    assert describe["messages"][0]["content"] == DESCRIBE_PROMPT
    assert describe["messages"][0]["images"]
    assert [m["role"] for m in decide["messages"]] == ["user", "assistant", "user"]
    assert decide["messages"][1]["content"] == "A is red, B is green, ? is red."
    assert decide["messages"][2]["content"] == DECIDE_PROMPT


def test_answers_are_kept_short():
    seen = []
    vote(OllamaJudge("AG1", "m", describe_tokens=100, decide_tokens=8, client=scripted("A", seen)))
    assert [body["options"]["num_predict"] for body in seen] == [100, 8]


def test_image_is_a_png():
    seen = []
    vote(OllamaJudge("AG1", "m", client=scripted("A", seen)))
    image = base64.b64decode(seen[0]["messages"][0]["images"][0])
    assert image[:8] == b"\x89PNG\r\n\x1a\n"


def test_prompts_never_reveal_the_colors():
    seen = []
    vote(OllamaJudge("AG1", "m", client=scripted("A", seen)))
    for prompt in (DESCRIBE_PROMPT, DECIDE_PROMPT):
        assert "#" not in prompt
    texts = json.dumps([m["content"] for body in seen for m in body["messages"]])
    assert PAIR.a not in texts and PAIR.b not in texts


@pytest.mark.parametrize("sample", ["a", "b"])
def test_a_judge_that_sees_is_always_right_despite_the_swaps(sample):
    shown = getattr(PAIR, sample)
    judge = OllamaJudge("AG1", "m", seed=3, client=client_for(sighted))
    expected = "A" if sample == "a" else "B"
    assert all(vote(judge, shown).choice == expected for _ in range(20))


def test_counterbalancing_turns_a_letter_bias_into_a_coin_flip():
    # A model that always says "A" would always vote A; with the swaps it votes A half the time.
    judge = OllamaJudge("AG1", "m", seed=1, client=scripted("A"))
    choices = [vote(judge).choice for _ in range(400)]
    assert choices.count("A") / 400 == pytest.approx(0.5, abs=0.08)


def test_biased_judges_no_longer_fail_together():
    # Two judges with the same "always A" model, different seeds: they agree about half the time.
    first = OllamaJudge("AG1", "m", seed=1, client=scripted("A"))
    second = OllamaJudge("AG2", "m", seed=2, client=scripted("A"))
    agree = sum(vote(first).choice == vote(second).choice for _ in range(400))
    assert agree / 400 == pytest.approx(0.5, abs=0.08)


def test_without_counterbalancing_the_bias_goes_straight_through():
    judge = OllamaJudge("AG1", "m", seed=1, counterbalance=False, client=scripted("A"))
    assert all(vote(judge).choice == "A" for _ in range(20))


def test_same_seed_gives_the_same_requests():
    def run(seed):
        seen = []
        judge = OllamaJudge("AG1", "m", seed=seed, client=scripted("A", seen))
        votes = [vote(judge).choice for _ in range(5)]
        return votes, [body["options"]["seed"] for body in seen]

    assert run(5) == run(5)
    assert run(5) != run(6)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A", "A"),
        ("B.", "B"),
        ("The ? square is green like B.\nANSWER: B", "B"),
        ('```json {"choice": "A"} ```', "A"),
        ("A is red and B is green, so the answer is B", "B"),
    ],
)
def test_answer_is_found_after_the_reasoning(text, expected):
    assert parse_letter(text) == expected


@pytest.mark.parametrize("answer", ["red", "both look the same", ""])
def test_unusable_reply_counts_as_no_vote(answer):
    with pytest.raises(TimeoutError):
        vote(OllamaJudge("AG1", "m", client=scripted(answer)))


def test_server_error_counts_as_no_vote():
    # Ollama answers 500 when the model does not fit in GPU memory.
    with pytest.raises(TimeoutError):
        vote(OllamaJudge("AG1", "m", client=scripted("A", status=500)))


def test_silent_server_counts_as_no_vote():
    with pytest.raises(TimeoutError):
        vote(OllamaJudge("AG1", "m", client=scripted(None)))


def test_thinking_is_switched_off_by_default():
    seen = []
    vote(OllamaJudge("AG2", "minicpm-v4.6:1b", client=scripted("A", seen)))
    assert all(body["think"] is False for body in seen)


def test_models_without_reasoning_mode_are_retried_without_think():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": '"gemma3:4b" does not support thinking'})
        return reply("A" if len(body["messages"]) > 1 else "Three squares.")

    judge = OllamaJudge("AG3", "gemma3:4b", seed=0, client=client_for(handler))
    vote(judge)
    vote(judge)
    assert ["think" in body for body in seen] == [True, False, False, False, False]


def test_warm_up_never_fails():
    assert asyncio.run(OllamaJudge("AG1", "m", client=scripted(None)).warm_up()) >= 0
