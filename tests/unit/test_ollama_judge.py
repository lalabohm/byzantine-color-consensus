import asyncio
import base64
import json

import httpx
import pytest

from byzantine_color_consensus.agents.judge import JudgeRequest
from byzantine_color_consensus.agents.ollama_judge import PROMPT, OllamaJudge, parse_choice
from byzantine_color_consensus.tasks.colors.levels import default_levels

PAIR = default_levels()[0]  # vermelho x verde


def fake_ollama(reply: str | None = None, status: int = 200, seen: list | None = None):
    """An httpx client whose 'server' is a Python function instead of Ollama."""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        if reply is None:
            raise httpx.ReadTimeout("no answer", request=request)
        return httpx.Response(status, json={"message": {"role": "assistant", "content": reply}})

    return httpx.AsyncClient(base_url="http://ollama", transport=httpx.MockTransport(handler))


def ask(judge, sample=None):
    return asyncio.run(judge.judge(JudgeRequest(PAIR, sample or PAIR.a)))


def test_vote_comes_from_the_model_reply():
    judge = OllamaJudge("AG1", "qwen3-vl:2b-instruct", client=fake_ollama('{"choice": "B"}'))
    vote = ask(judge)
    assert (vote.agent_id, vote.choice) == ("AG1", "B")


def test_request_carries_the_image_and_the_answer_schema():
    seen = []
    judge = OllamaJudge(
        "AG1", "gemma3:4b", seed=1, client=fake_ollama('{"choice": "A"}', seen=seen)
    )
    ask(judge)
    body = seen[0]
    assert body["model"] == "gemma3:4b"
    assert body["stream"] is False
    assert body["format"]["properties"]["choice"]["enum"] == ["A", "B"]
    image = base64.b64decode(body["messages"][0]["images"][0])
    assert image[:8] == b"\x89PNG\r\n\x1a\n"


def test_prompt_never_reveals_the_colors():
    seen = []
    judge = OllamaJudge("AG1", "gemma3:4b", client=fake_ollama('{"choice": "A"}', seen=seen))
    ask(judge)
    text = seen[0]["messages"][0]["content"]
    assert text == PROMPT
    assert "#" not in text
    assert PAIR.a not in json.dumps(seen[0]) and PAIR.b not in json.dumps(seen[0])


def test_thinking_is_switched_off_by_default():
    seen = []
    judge = OllamaJudge("AG2", "minicpm-v4.6:1b", client=fake_ollama('{"choice": "A"}', seen=seen))
    ask(judge)
    assert seen[0]["think"] is False


def test_same_seed_sends_the_same_sampling_seeds():
    def seeds(seed):
        seen = []
        judge = OllamaJudge("AG1", "m", seed=seed, client=fake_ollama('{"choice": "A"}', seen=seen))
        for _ in range(3):
            ask(judge)
        return [body["options"]["seed"] for body in seen]

    assert seeds(5) == seeds(5)
    assert seeds(5) != seeds(6)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"choice": "A"}', "A"),
        ('The squares look alike.\n</think>\n{"choice": "B"}', "B"),
        ('{"note": "thinking"} then {"choice": "A"}', "A"),
    ],
)
def test_answer_is_found_even_with_text_around_it(reply, expected):
    assert parse_choice(reply) == expected


@pytest.mark.parametrize("reply", ["red", '{"choice": "C"}', "{not json}"])
def test_unusable_reply_counts_as_no_vote(reply):
    judge = OllamaJudge("AG1", "m", client=fake_ollama(reply))
    with pytest.raises(TimeoutError):
        ask(judge)


def test_server_error_counts_as_no_vote():
    # Ollama answers 500 when the model does not fit in GPU memory.
    judge = OllamaJudge("AG1", "m", client=fake_ollama('{"error": "unexpected EOF"}', status=500))
    with pytest.raises(TimeoutError):
        ask(judge)


def test_silent_server_counts_as_no_vote():
    judge = OllamaJudge("AG1", "m", client=fake_ollama(None))
    with pytest.raises(TimeoutError):
        ask(judge)


def test_warm_up_never_fails():
    judge = OllamaJudge("AG1", "m", client=fake_ollama(None))
    assert asyncio.run(judge.warm_up()) >= 0


def test_models_without_reasoning_mode_are_retried_without_think():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": '"gemma3:4b" does not support thinking'})
        return httpx.Response(200, json={"message": {"content": '{"choice": "A"}'}})

    client = httpx.AsyncClient(base_url="http://ollama", transport=httpx.MockTransport(handler))
    judge = OllamaJudge("AG3", "gemma3:4b", client=client)
    assert ask(judge).choice == "A"
    assert ask(judge).choice == "A"
    assert ["think" in body for body in seen] == [True, False, False]
