"""OpenAI-compatible HTTP API (subset): /v1/completions, /v1/chat/completions."""

import json
import time
import uuid
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel

from kvserve.async_engine import AsyncLLMEngine, EngineError
from kvserve.sequence import SamplingParams
from kvserve.tokenizer import IncrementalDetokenizer, StopStringFilter, Tokenizer

MAX_STOP_STRINGS = 4  # same limit as the OpenAI API
MAX_STOP_LEN = 256


class StreamOptions(BaseModel):
    include_usage: bool = False


class _Common(BaseModel):
    model: str | None = None
    temperature: float = 1.0
    top_p: float = 1.0
    stop: str | list[str] | None = None
    stream: bool = False
    seed: int | None = None
    ignore_eos: bool = False  # extension: benchmarks need exact output lengths
    stream_options: StreamOptions | None = None


class CompletionRequest(_Common):
    prompt: str | list[int]
    max_tokens: int = 16


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(_Common):
    messages: list[ChatMessage]
    max_tokens: int | None = None


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": "invalid_request_error"}},
    )


def create_app(engine: AsyncLLMEngine, tokenizer: Tokenizer, model_name: str) -> FastAPI:
    app = FastAPI(title="kvserve")
    max_model_len = engine.engine.max_model_len

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_: Request, exc: RequestValidationError):
        return _error(400, str(exc.errors()))

    async def run(prompt_ids, params, stops) -> AsyncIterator[tuple[str, str | None, int]]:
        """Yields one (text delta, finish_reason or None, tokens so far) per token. The
        delta may be empty (half a UTF-8 char, or text held back by a stop string)."""
        detok = IncrementalDetokenizer(tokenizer)
        stop_filter = StopStringFilter(stops)
        n = 0
        events = engine.generate(prompt_ids, params)
        try:
            async for ev in events:
                n += 1
                text, stopped = stop_filter.push(detok.push(ev.token_id))
                if stopped:
                    yield text, "stop", n
                    return
                if ev.finish_reason is not None:
                    yield text + stop_filter.flush(), ev.finish_reason, n
                    return
                yield text, None, n
        finally:
            await events.aclose()  # aborts the sequence if we stopped early

    async def respond(
        req: _Common, prompt_ids: list[int], max_tokens: int, chat: bool, http: Request
    ):
        try:
            params = SamplingParams(
                max_tokens=max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                seed=req.seed,
                ignore_eos=req.ignore_eos,
            )
            engine.validate(prompt_ids)
            stops = [req.stop] if isinstance(req.stop, str) else (req.stop or [])
            if len(stops) > MAX_STOP_STRINGS or any(len(x) > MAX_STOP_LEN for x in stops):
                raise ValueError(
                    f"at most {MAX_STOP_STRINGS} stop strings of {MAX_STOP_LEN} chars each"
                )
        except ValueError as e:
            return _error(400, str(e))
        rid = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}"
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"

        def usage(n: int) -> dict:
            return {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": n,
                "total_tokens": len(prompt_ids) + n,
            }

        def choice(text: str, finish: str | None, delta: bool) -> dict:
            if not chat:
                return {"index": 0, "text": text, "finish_reason": finish}
            key = "delta" if delta else "message"
            return {
                "index": 0,
                key: {"role": "assistant", "content": text},
                "finish_reason": finish,
            }

        if req.stream:

            async def sse():
                head = {
                    "id": rid,
                    "object": obj + ".chunk" if chat else obj,
                    "created": created,
                    "model": model_name,
                }
                n = 0
                try:
                    async for text, finish, count in run(prompt_ids, params, stops):
                        n = count
                        chunk = {**head, "choices": [choice(text, finish, delta=True)]}
                        yield f"data: {json.dumps(chunk)}\n\n"
                    if req.stream_options and req.stream_options.include_usage:
                        chunk = {**head, "choices": [], "usage": usage(n)}
                        yield f"data: {json.dumps(chunk)}\n\n"
                except EngineError as e:
                    yield f"data: {json.dumps({'error': {'message': str(e)}})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        # Starlette cancels a streaming response when the client leaves, but not a plain
        # one: check between tokens so an abandoned request stops holding KV and compute.
        parts: list[str] = []
        finish, n = None, 0
        tokens = run(prompt_ids, params, stops)
        try:
            async for text, reason, count in tokens:
                parts.append(text)
                finish, n = reason, count
                if reason is None and await http.is_disconnected():
                    return Response(status_code=499)  # nobody will read it
        except EngineError as e:
            return _error(500, str(e))
        finally:
            await tokens.aclose()  # aborts the sequence if it is still running
        return {
            "id": rid,
            "object": obj,
            "created": created,
            "model": model_name,
            "choices": [choice("".join(parts), finish, delta=False)],
            "usage": usage(n),
        }

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, http: Request):
        ids = tokenizer.encode(req.prompt) if isinstance(req.prompt, str) else req.prompt
        return await respond(req, ids, req.max_tokens, chat=False, http=http)

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest, http: Request):
        ids = tokenizer.encode(
            tokenizer.apply_chat_template([m.model_dump() for m in req.messages])
        )
        max_tokens = (
            req.max_tokens if req.max_tokens is not None else max(1, max_model_len - len(ids))
        )
        return await respond(req, ids, max_tokens, chat=True, http=http)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.get("/metrics")
    async def metrics():
        lines = []
        for name, value in engine.stats.items():
            kind = (
                "counter" if name.startswith("num_preemptions") or "generated" in name else "gauge"
            )
            lines += [f"# TYPE kvserve_{name} {kind}", f"kvserve_{name} {value}"]
        return PlainTextResponse("\n".join(lines) + "\n")

    return app
