import asyncio
import json

import httpx
import pytest
import torch

from kvserve.async_engine import AsyncLLMEngine
from kvserve.engine import LLMEngine
from kvserve.sequence import SamplingParams
from kvserve.server import create_app
from kvserve.tokenizer import Tokenizer


@pytest.fixture
async def served(tiny_model, tiny_model_dir):
    model, cfg = tiny_model
    tok = Tokenizer.from_model_dir(tiny_model_dir)
    engine = LLMEngine(
        model,
        cfg,
        kind="continuous",
        device="cpu",
        dtype=torch.float32,
        eos_token_ids=tok.eos_token_ids,
        kv_tokens=2048,
        max_model_len=128,
    )
    aengine = AsyncLLMEngine(engine)
    aengine.start()
    app = create_app(aengine, tok, model_name="tiny")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        yield client, aengine
    aengine.stop()


async def test_completion_non_streaming(served):
    client, _ = served
    r = await client.post(
        "/v1/completions",
        json={"prompt": "hello world", "max_tokens": 5, "temperature": 0, "ignore_eos": True},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion"
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"]["completion_tokens"] == 5


async def test_completion_accepts_token_ids(served):
    client, _ = served
    r = await client.post(
        "/v1/completions", json={"prompt": [5, 6, 7], "max_tokens": 3, "ignore_eos": True}
    )
    assert r.status_code == 200 and r.json()["usage"]["prompt_tokens"] == 3


async def test_streaming_sends_chunks_then_done(served):
    client, _ = served
    r = await client.post(
        "/v1/completions",
        json={
            "prompt": "the quick",
            "max_tokens": 6,
            "temperature": 0,
            "stream": True,
            "ignore_eos": True,
        },
    )
    events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    streamed = "".join(c["choices"][0]["text"] for c in chunks)
    full = (
        await client.post(
            "/v1/completions",
            json={"prompt": "the quick", "max_tokens": 6, "temperature": 0, "ignore_eos": True},
        )
    ).json()
    assert streamed == full["choices"][0]["text"]


async def test_chat_completion(served):
    client, _ = served
    r = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "ignore_eos": True},
    )
    assert r.status_code == 200
    msg = r.json()["choices"][0]["message"]
    assert msg["role"] == "assistant" and isinstance(msg["content"], str)


async def test_stop_string_is_excluded_and_finishes(served):
    client, _ = served
    base = {"prompt": "hello", "max_tokens": 12, "temperature": 0, "ignore_eos": True}
    text = (await client.post("/v1/completions", json=base)).json()["choices"][0]["text"]
    stop = text[3:5]
    assert stop, "need generated text to pick a stop string from"
    r = (await client.post("/v1/completions", json={**base, "stop": [stop]})).json()
    assert r["choices"][0]["text"] == text[: text.index(stop)]
    assert r["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": "x " * 500, "max_tokens": 4},  # longer than max_model_len
        {"prompt": [1, 99999], "max_tokens": 4},  # out-of-vocab id
        {"prompt": "hi", "temperature": -1},
        {"prompt": "hi", "max_tokens": 0},
        {"prompt": "", "max_tokens": 4},
    ],
)
async def test_bad_requests_get_400_and_engine_keeps_serving(served, body):
    client, _ = served
    r = await client.post("/v1/completions", json=body)
    assert r.status_code == 400
    ok = await client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 2})
    assert ok.status_code == 200


async def test_health_and_metrics(served):
    client, _ = served
    assert (await client.get("/health")).json() == {"status": "ok"}
    text = (await client.get("/metrics")).text
    assert "kvserve_kv_cache_usage" in text and "kvserve_num_running" in text


async def test_closing_a_stream_aborts_and_frees_kv(served):
    _, aengine = served
    alloc = aengine.engine.scheduler.allocator
    total = alloc.num_free_blocks
    stream = aengine.generate([5, 6, 7, 8], SamplingParams(max_tokens=100, ignore_eos=True))
    await anext(stream)
    await stream.aclose()
    for _ in range(100):
        if alloc.num_free_blocks == total and not aengine.engine.has_work():
            break
        await asyncio.sleep(0.01)
    assert alloc.num_free_blocks == total


async def test_unexpected_error_adding_request_fails_only_that_request(served, monkeypatch):
    client, aengine = served
    real_add = aengine.engine.add_request

    def boom(*a, **kw):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(aengine.engine, "add_request", boom)
    r = await client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 2})
    assert r.status_code == 500
    assert "secret" not in r.text  # internals are logged, not sent to clients
    monkeypatch.setattr(aengine.engine, "add_request", real_add)
    ok = await client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 2})
    assert ok.status_code == 200


async def test_non_streaming_client_disconnect_aborts_and_frees_kv(tiny_model, tiny_model_dir):
    model, cfg = tiny_model
    tok = Tokenizer.from_model_dir(tiny_model_dir)
    engine = LLMEngine(
        model,
        cfg,
        kind="continuous",
        device="cpu",
        dtype=torch.float32,
        eos_token_ids=tok.eos_token_ids,
        kv_tokens=2048,
        max_model_len=1024,
    )
    aengine = AsyncLLMEngine(engine)
    aengine.start()
    app = create_app(aengine, tok, model_name="tiny")
    body = json.dumps({"prompt": [5, 6, 7], "max_tokens": 1000, "ignore_eos": True}).encode()
    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}  # the client is gone once the body is sent

    async def send(message):
        pass

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/completions",
        "raw_path": b"/v1/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"host", b"t")],
        "client": ("127.0.0.1", 1),
        "server": ("t", 80),
    }
    try:
        await asyncio.wait_for(app(scope, receive, send), timeout=60)
        alloc = engine.scheduler.allocator
        for _ in range(200):
            if not engine.has_work():
                break
            await asyncio.sleep(0.01)
        assert not engine.has_work()
        assert alloc.num_free_blocks == alloc.num_blocks
        assert engine.num_generated < 1000  # stopped early, not run to max_tokens
    finally:
        aengine.stop()


async def test_streaming_reports_usage_when_asked(served):
    client, _ = served
    r = await client.post(
        "/v1/completions",
        json={
            "prompt": [5, 6, 7],
            "max_tokens": 4,
            "stream": True,
            "ignore_eos": True,
            "stream_options": {"include_usage": True},
        },
    )
    events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    last = json.loads(events[-2])
    assert last["choices"] == []
    assert last["usage"] == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
