"""Open-loop load generator: requests are sent on their arrival schedule whether
or not earlier ones have finished, like real traffic."""

import asyncio
import json
import time
from dataclasses import dataclass

import httpx

from kvserve.bench.workload import BenchRequest, poisson_arrivals


@dataclass
class RequestResult:
    sent: float
    first_token: float
    done: float
    output_tokens: int


async def _one(
    client: httpx.AsyncClient, req: BenchRequest, model: str | None = None
) -> RequestResult:
    body = {
        "prompt": req.prompt_ids,
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if model is not None:
        body["model"] = model
    sent = time.perf_counter()
    first = None
    chunks = 0
    reported = None
    async with client.stream("POST", "/v1/completions", json=body, timeout=None) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            if chunk.get("usage"):
                reported = chunk["usage"]["completion_tokens"]
            if chunk.get("choices"):
                first = first or time.perf_counter()
                chunks += 1
    # Servers may pack several tokens into one chunk; trust their usage report when given.
    tokens = reported if reported is not None else chunks
    return RequestResult(sent, first or time.perf_counter(), time.perf_counter(), tokens)


async def run_benchmark(
    client: httpx.AsyncClient,
    work: list[BenchRequest],
    rate: float,
    seed: int = 0,
    model: str | None = None,
) -> list[RequestResult]:
    arrivals = poisson_arrivals(len(work), rate, seed)
    t0 = time.perf_counter()

    async def scheduled(req: BenchRequest, at: float) -> RequestResult:
        await asyncio.sleep(max(0.0, t0 + at - time.perf_counter()))
        return await _one(client, req, model)

    return list(
        await asyncio.gather(*(scheduled(w, a) for w, a in zip(work, arrivals, strict=True)))
    )
