import numpy as np


def percentile(xs: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs, dtype=float), q))


def summarize(results) -> dict:
    """Serving metrics over one run. TTFT = time to first token; TPOT = mean time
    per output token after the first; e2e = request latency."""
    start = min(r.sent for r in results)
    end = max(r.done for r in results)
    ttft = [r.first_token - r.sent for r in results]
    tpot = [
        (r.done - r.first_token) / (r.output_tokens - 1) for r in results if r.output_tokens > 1
    ]
    e2e = [r.done - r.sent for r in results]
    out = {
        "num_requests": len(results),
        "duration_s": end - start,
        "output_tokens": sum(r.output_tokens for r in results),
        "output_tok_s": sum(r.output_tokens for r in results) / (end - start),
        "req_s": len(results) / (end - start),
    }
    for name, xs in (("ttft", ttft), ("tpot", tpot), ("e2e", e2e)):
        for q in (50, 90, 99):
            out[f"{name}_p{q}_s"] = percentile(xs, q)
    return out
