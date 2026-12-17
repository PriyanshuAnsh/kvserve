"""Seeded synthetic workload: lognormal prompt/output lengths, random token prompts.

Synthetic on purpose: no dataset download or licence, and the length
distribution is explicit and reproducible. Prompts are random token ids, so
attention cost depends on length only; `ignore_eos` forces exact output lengths.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BenchRequest:
    prompt_ids: list[int]
    max_tokens: int


def _lognormal_lengths(rng, n: int, median: int, sigma: float, clip: tuple[int, int]):
    raw = rng.lognormal(mean=math.log(median), sigma=sigma, size=n)
    return np.clip(np.round(raw), *clip).astype(int).tolist()


def make_workload(
    n: int,
    seed: int = 0,
    in_median: int = 128,
    in_clip: tuple[int, int] = (16, 512),
    out_median: int = 96,
    out_clip: tuple[int, int] = (16, 384),
    sigma: float = 0.7,
    vocab_range: tuple[int, int] = (1000, 100_000),
) -> list[BenchRequest]:
    rng = np.random.default_rng(seed)
    ins = _lognormal_lengths(rng, n, in_median, sigma, in_clip)
    outs = _lognormal_lengths(rng, n, out_median, sigma, out_clip)
    return [
        BenchRequest(rng.integers(*vocab_range, size=i).tolist(), o)
        for i, o in zip(ins, outs, strict=True)
    ]


def poisson_arrivals(n: int, rate: float, seed: int = 0) -> list[float]:
    """Arrival offsets (seconds) of a Poisson process; rate=inf sends all at t=0."""
    if math.isinf(rate):
        return [0.0] * n
    gaps = np.random.default_rng(seed).exponential(1.0 / rate, size=n)
    return np.cumsum(gaps).tolist()
