"""HTTP layer tests against the real FastAPI app with a tiny random model.

These assert the *contract*, not the text: shapes, status codes, SSE framing,
usage accounting, cancellation and error envelopes. The fake tokenizer maps token
ids to bytes so detokenisation and the streaming buffer are still exercised.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from helpers import FakeTokenizer, make_engine, tiny_config, tiny_engine_config

from nanoinfer.api.app import _cut_at_stop, create_app
from nanoinfer.serving.engine import EngineError, EngineOverloaded


@pytest.fixture()
def client():
    config = tiny_config()
    engine_config = tiny_engine_config(num_kv_blocks=64, max_model_len=256)
    engine = make_engine(config=config, engine_config=engine_config, seed=4)
    tokenizer = FakeTokenizer()
    engine.tokenizer = tokenizer  # type: ignore[attr-defined]
    app = create_app(engine, tokenizer, model_name="tiny-random")
    with TestClient(app) as test_client:
        yield test_client


def chat_payload(**overrides):
    payload = {
        "model": "tiny-random",
        "messages": [{"role": "user", "content": "hello there"}],
        "max_tokens": 5,
        "temperature": 0.0,
    }
    payload.update(overrides)
    return payload


def parse_sse(raw: str) -> list[dict]:
    events = []
    for block in raw.split("\n\n"):
        block = block.strip()
        if not block.startswith("data: "):
            continue
        data = block[len("data: ") :]
        if data == "[DONE]":
            events.append({"done": True})
            continue
        events.append(json.loads(data))
    return events


# -- discovery ---------------------------------------------------------------
def test_healthz(client):
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["model"] == "tiny-random"
    assert body["engine_running"] is True


def test_models_endpoint(client):
    body = client.get("/v1/models").json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == "tiny-random"


def test_metrics_endpoint(client):
    client.post("/v1/chat/completions", json=chat_payload())
    text = client.get("/metrics").text
    assert "nanoinfer_requests_total" in text
    assert "nanoinfer_kv_cache_usage_ratio" in text


def test_stats_endpoint(client):
    body = client.get("/stats").json()
    assert body["kv_cache"]["block_size"] == 4
    assert body["num_params"] > 0


# -- chat completions --------------------------------------------------------
def test_chat_completion_non_streaming(client):
    response = client.post("/v1/chat/completions", json=chat_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["finish_reason"] in ("stop", "length")
    usage = body["usage"]
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] == 5
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_chat_completion_streaming_frames(client):
    with client.stream("POST", "/v1/chat/completions", json=chat_payload(stream=True, max_tokens=4)) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        raw = "".join(response.iter_text())

    events = parse_sse(raw)
    assert events[-1] == {"done": True}
    chunks = [e for e in events if "choices" in e]
    assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
    finish = [e for e in chunks if e["choices"][0]["finish_reason"]]
    assert finish and finish[0]["choices"][0]["finish_reason"] in ("stop", "length")


def test_streaming_and_non_streaming_agree(client):
    non_stream = client.post("/v1/chat/completions", json=chat_payload(temperature=0.0, max_tokens=6)).json()
    with client.stream(
        "POST", "/v1/chat/completions", json=chat_payload(temperature=0.0, max_tokens=6, stream=True)
    ) as response:
        raw = "".join(response.iter_text())
    streamed_text = "".join(
        e["choices"][0]["delta"].get("content") or ""
        for e in parse_sse(raw)
        if "choices" in e
    )
    assert streamed_text == non_stream["choices"][0]["message"]["content"]


def test_stop_string_truncates_output(client):
    """With a one-character stop the completion must be cut short."""
    body = client.post(
        "/v1/chat/completions",
        json=chat_payload(max_tokens=8, stop="\x00"),
    ).json()
    assert "\x00" not in body["choices"][0]["message"]["content"]


def test_max_completion_tokens_alias(client):
    body = client.post("/v1/chat/completions", json=chat_payload(max_tokens=None, max_completion_tokens=3)).json()
    assert body["usage"]["completion_tokens"] == 3


def test_n_greater_than_one_rejected(client):
    response = client.post("/v1/chat/completions", json=chat_payload(n=2))
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert "n > 1" in error["message"]


def test_context_overflow_returns_400(client):
    response = client.post("/v1/chat/completions", json=chat_payload(max_tokens=500))
    assert response.status_code == 400
    assert "max_model_len" in response.json()["error"]["message"]


def test_invalid_json_body_returns_422(client):
    response = client.post("/v1/chat/completions", json={"messages": []})
    assert response.status_code == 422


def test_auth_required_when_key_configured():
    engine = make_engine(seed=1)
    tokenizer = FakeTokenizer()
    engine.tokenizer = tokenizer  # type: ignore[attr-defined]
    app = create_app(engine, tokenizer, model_name="tiny", api_key="secret")
    with TestClient(app) as client:
        assert client.get("/v1/models").status_code == 401
        ok = client.get("/v1/models", headers={"Authorization": "Bearer secret"})
        assert ok.status_code == 200
        assert client.post("/v1/chat/completions", json=chat_payload()).status_code == 401


# -- legacy completions ------------------------------------------------------
def test_text_completion_non_streaming(client):
    response = client.post("/v1/completions", json={"model": "tiny", "prompt": "hi", "max_tokens": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "text_completion"
    assert body["usage"]["completion_tokens"] == 3


def test_text_completion_streaming(client):
    with client.stream(
        "POST", "/v1/completions", json={"model": "tiny", "prompt": "hi", "max_tokens": 3, "stream": True}
    ) as response:
        raw = "".join(response.iter_text())
    events = parse_sse(raw)
    assert any("choices" in e for e in events)


# -- helpers -----------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "stops", "expected"),
    [
        ("hello world", (), ("hello world", False)),
        ("hello\n\nworld", ("\n\n",), ("hello", True)),
        ("abcSTOPdef", ("STOP",), ("abc", True)),
        ("abcZZ", ("ZZ", "STOP"), ("abc", True)),
        ("no match here", ("XYZ",), ("no match here", False)),
    ],
)
def test_cut_at_stop(text, stops, expected):
    assert _cut_at_stop(text, stops) == expected


def test_stop_buffer_never_leaks_partial_match():
    from nanoinfer.api.app import StopStringBuffer

    buffer = StopStringBuffer(("END",))
    emitted = ""
    for char in "hello END world":
        emitted += buffer.push(char)
    assert buffer.stopped
    assert "END" not in emitted
    assert emitted == "hello "


# -- load shedding ------------------------------------------------------------
def test_queue_full_returns_429_with_retry_after(monkeypatch):
    """A full admission queue is a 429 with Retry-After, not a 500 or a hang."""
    engine = make_engine(
        config=tiny_config(), engine_config=tiny_engine_config(num_kv_blocks=64), seed=4
    )
    tokenizer = FakeTokenizer()
    engine.tokenizer = tokenizer  # type: ignore[attr-defined]
    app = create_app(engine, tokenizer, model_name="tiny-random")

    def overloaded(*args, **kwargs):
        raise EngineOverloaded("server at capacity: 8 waiting", retry_after=3.0)

    monkeypatch.setattr(engine, "add_request", overloaded)
    with TestClient(app) as client:
        for stream in (False, True):
            response = client.post(
                "/v1/chat/completions", json=chat_payload(stream=stream)
            )
            assert response.status_code == 429, stream
            assert response.headers["Retry-After"] == "3"
            assert response.json()["error"]["type"] == "server_overloaded"
        completion = client.post(
            "/v1/completions", json={"model": "tiny-random", "prompt": "hi", "max_tokens": 2}
        )
        assert completion.status_code == 429
        assert completion.json()["error"]["type"] == "server_overloaded"
        # The rest of the contract still works under normal (non-overloaded) use.
        assert client.get("/healthz").status_code == 200


def test_post_admission_capacity_failure_returns_503(monkeypatch):
    """A request admitted and then out of KV memory is retryable, not a 500/400."""
    engine = make_engine(
        config=tiny_config(), engine_config=tiny_engine_config(num_kv_blocks=64), seed=4
    )
    tokenizer = FakeTokenizer()
    engine.tokenizer = tokenizer  # type: ignore[attr-defined]
    app = create_app(engine, tokenizer, model_name="tiny-random")

    def exhausted(*args, **kwargs):
        raise EngineError("could not grow KV cache mid-generation", error_type="server_overloaded")

    monkeypatch.setattr(engine, "generate_text_result", exhausted)
    with TestClient(app) as client:
        for path, payload in (
            ("/v1/chat/completions", chat_payload(stream=False)),
            ("/v1/completions", {"model": "tiny-random", "prompt": "hi", "max_tokens": 2}),
        ):
            response = client.post(path, json=payload)
            assert response.status_code == 503, path
            assert response.headers["Retry-After"] == "1"
            assert response.json()["error"]["type"] == "server_overloaded"


def test_rate_limit_returns_429_after_burst():
    """Per-client token bucket: the burst passes, the next request backs off."""
    engine = make_engine(
        config=tiny_config(), engine_config=tiny_engine_config(num_kv_blocks=64), seed=4
    )
    tokenizer = FakeTokenizer()
    engine.tokenizer = tokenizer  # type: ignore[attr-defined]
    app = create_app(
        engine, tokenizer, model_name="tiny-random", rate_limit_rps=0.001, rate_limit_burst=1
    )
    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json=chat_payload(max_tokens=1))
        assert first.status_code == 200
        second = client.post("/v1/chat/completions", json=chat_payload(max_tokens=1))
        assert second.status_code == 429
        assert second.headers["Retry-After"]
        assert second.json()["error"]["type"] == "rate_limit_error"
        # Non-generation endpoints are not rate limited.
        assert client.get("/healthz").status_code == 200
