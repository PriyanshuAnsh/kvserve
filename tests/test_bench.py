import json
import math

import httpx
import pytest
import torch

from kvserve.bench.client import RequestResult, run_benchmark
from kvserve.bench.metrics import percentile, summarize
from kvserve.bench.workload import BenchRequest, make_workload, poisson_arrivals


def test_workload_is_deterministic_and_clipped():
    a = make_workload(200, seed=3, vocab_range=(10, 500))
    b = make_workload(200, seed=3, vocab_range=(10, 500))
    assert a == b
    assert all(16 <= len(r.prompt_ids) <= 512 and 16 <= r.max_tokens <= 384 for r in a)
    assert all(10 <= t < 500 for r in a for t in r.prompt_ids)
    assert make_workload(200, seed=4, vocab_range=(10, 500)) != a


def test_poisson_arrivals_have_expected_rate():
    times = poisson_arrivals(5000, rate=4.0, seed=0)
    assert times == sorted(times)
    assert abs(len(times) / times[-1] - 4.0) < 0.3
    assert poisson_arrivals(3, rate=math.inf, seed=0) == [0.0, 0.0, 0.0]


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 99) == 5


def test_summarize_computes_latency_and_throughput():
    results = [
        RequestResult(sent=0.0, first_token=0.5, done=2.5, output_tokens=5),
        RequestResult(sent=1.0, first_token=1.2, done=3.0, output_tokens=10),
    ]
    s = summarize(results)
    assert s["duration_s"] == 3.0
    assert s["output_tok_s"] == pytest.approx(15 / 3.0)
    assert s["ttft_p50_s"] == pytest.approx(0.35)
    assert s["tpot_p50_s"] == pytest.approx((0.5 + 0.2) / 2)  # (2.0/4 + 1.8/9) / 2
    assert s["e2e_p99_s"] == pytest.approx(2.5 - 0.0 + (2.0 - 2.5) * 0.01)
    assert s["num_requests"] == 2


async def test_run_benchmark_against_tiny_server(tiny_model, tiny_model_dir):
    from kvserve.async_engine import AsyncLLMEngine
    from kvserve.engine import LLMEngine
    from kvserve.server import create_app
    from kvserve.tokenizer import Tokenizer

    model, cfg = tiny_model
    tok = Tokenizer.from_model_dir(tiny_model_dir)
    engine = LLMEngine(
        model,
        cfg,
        kind="continuous",
        device="cpu",
        dtype=torch.float32,
        eos_token_ids=tok.eos_token_ids,
        kv_tokens=4096,
        max_model_len=1024,
    )
    aengine = AsyncLLMEngine(engine)
    aengine.start()
    try:
        transport = httpx.ASGITransport(app=create_app(aengine, tok, "tiny"))
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            work = make_workload(6, seed=0, vocab_range=(3, 500), out_median=8, out_clip=(4, 12))
            results = await run_benchmark(client, work, rate=math.inf, seed=0)
    finally:
        aengine.stop()
    assert [r.output_tokens for r in results] == [w.max_tokens for w in work]
    assert all(r.sent <= r.first_token <= r.done for r in results)


async def test_client_counts_tokens_from_reported_usage_when_chunks_pack_tokens():
    # vLLM may put several tokens in one SSE chunk; the final usage chunk is the truth.
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        chunks = [
            {"choices": [{"index": 0, "text": "ab", "finish_reason": None}]},
            {"choices": [{"index": 0, "text": "cd", "finish_reason": "length"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 4}},
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    work = [BenchRequest(prompt_ids=[1, 2, 3], max_tokens=4)]
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        [res] = await run_benchmark(client, work, rate=math.inf, seed=0)
    assert seen["body"]["stream_options"] == {"include_usage": True}
    assert res.output_tokens == 4


def test_parse_metrics_reads_kvserve_and_vllm_names():
    from kvserve.bench.run import parse_metrics

    kv = "# TYPE kvserve_num_running gauge\nkvserve_num_running 7\nkvserve_kv_cache_usage 0.5\n"
    assert parse_metrics(kv) == {"num_running": 7.0, "kv_cache_usage": 0.5}
    vllm = (
        "# HELP vllm:num_requests_running Number of requests running.\n"
        'vllm:num_requests_running{engine="0",model_name="m"} 12.0\n'
        'vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.25\n'
        'vllm:num_preemptions_total{engine="0",model_name="m"} 3.0\n'
        'vllm:num_requests_waiting{engine="0",model_name="m"} 1.0\n'
    )
    assert parse_metrics(vllm) == {
        "num_running": 12.0,
        "kv_cache_usage": 0.25,
        "num_preemptions": 3.0,
        "num_waiting": 1.0,
    }


def test_server_command_template_fills_in_benchmark_settings():
    from kvserve.bench.run import main_parser, server_command

    args = main_parser().parse_args(
        [
            "--out", "x", "--label", "vllm", "--kv-gb", "0.5", "--port", "9000",
            "--server-cmd", "vllm serve M --port {port} --kv-cache-memory {kv_bytes} "
            "--max-model-len {max_model_len} --max-num-seqs {max_num_seqs}",
        ]
    )  # fmt: skip
    assert args.engine_list == ["vllm"]
    assert server_command("vllm", args) == [
        "vllm", "serve", "M", "--port", "9000", "--kv-cache-memory", str(2**29),
        "--max-model-len", "1024", "--max-num-seqs", "64",
    ]  # fmt: skip
    plain = main_parser().parse_args(["--out", "x", "--engines", "static"])
    assert plain.engine_list == ["static"]
    assert server_command("static", plain)[1:5] == ["-m", "kvserve", "serve", "--engine"]
