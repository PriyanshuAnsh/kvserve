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


async def _one(client: httpx.AsyncClient, req: BenchRequest) -> RequestResult:
    body = {
        "prompt": req.prompt_ids,
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    sent = time.perf_counter()
    first = None
    tokens = 0
    async with client.stream("POST", "/v1/completions", json=body, timeout=None) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            first = first or time.perf_counter()
            tokens += 1  # the server sends one chunk per generated token
    return RequestResult(sent, first or time.perf_counter(), time.perf_counter(), tokens)


async def run_benchmark(
    client: httpx.AsyncClient, work: list[BenchRequest], rate: float, seed: int = 0
) -> list[RequestResult]:
    arrivals = poisson_arrivals(len(work), rate, seed)
    t0 = time.perf_counter()

    async def scheduled(req: BenchRequest, at: float) -> RequestResult:
        await asyncio.sleep(max(0.0, t0 + at - time.perf_counter()))
        return await _one(client, req)

    return list(
        await asyncio.gather(*(scheduled(w, a) for w, a in zip(work, arrivals, strict=True)))
    )
