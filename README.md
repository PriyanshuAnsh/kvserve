# kvserve

An LLM inference server built from scratch in Python and PyTorch: paged KV cache,
continuous batching with preemption, and an OpenAI-compatible streaming API. Every
serving component (model forward pass, attention over a paged cache, block allocator,
scheduler, sampler, detokenizer, HTTP layer) is written here; the only model-side
dependencies are `torch`, `safetensors`, and `tokenizers`.

It serves [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
and ships with a benchmark that compares three engines **at the same KV-cache memory
budget**: continuous batching + paged KV, static batching, and one-request-at-a-time.

## Results (Apple M1, 8 GB)

![benchmark summary](bench/results/apple-m1/summary.png)

64 requests per run, Poisson arrivals, 3 repeats, 0.25 GiB of KV cache for every engine.
Full table: [`bench/results/apple-m1/summary.md`](bench/results/apple-m1/summary.md).

| at 2 req/s | output tok/s | p99 TTFT | p99 latency | peak concurrent seqs |
|---|---|---|---|---|
| continuous + paged | **165** | **0.57 s** | **23.8 s** | 28 |
| static batching | 92 | 39.7 s | 50.7 s | 21 |
| naive | 33 | 190.6 s | 192.6 s | 1 |

- **1.8× the throughput of static batching at 2 req/s, 1.9× when all 64 requests arrive at
  once** (190 vs 98 tok/s), and 5.8× naive.
- **p99 time-to-first-token stays under 0.6 s up to 2 req/s**, while static batching's grows
  to 40 s: a new request joins the running batch on the next step instead of waiting for the
  current batch to drain.
- **Same memory, 3× the concurrency.** Static batching must reserve `max_model_len` (1024)
  slots per sequence, so 0.25 GiB fits 21 sequences. Paged allocation reserves only what each
  sequence uses, so the same budget held all 64.

The cost is per-token latency under heavy load: with all 64 requests in flight, median time
per output token is 180 ms against static's 66 ms, because the batch is 3× larger and new
prefills share steps with ongoing decodes. Chunked prefill (see roadmap) targets this.

## kvserve vs vLLM (RTX 3090)

The same benchmark on a rented NVIDIA RTX 3090 (24 GB), with
[vLLM](https://github.com/vllm-project/vllm) 0.35.0 as a reference, all at the same 0.25 GiB KV
budget. vLLM ran with prefix caching off, since kvserve has none.

![kvserve vs vLLM, equal KV memory](bench/results/rtx3090-equal-kv/summary.png)

| all 128 requests at once | output tok/s | p99 TTFT | median time per token |
|---|---|---|---|
| vLLM 0.35.0 | **6,516** | **1.2 s** | **7 ms** |
| kvserve continuous + paged | 849 | 6.1 s | 41 ms |
| kvserve static batching | 234 | 50.5 s | 31 ms |

- **Continuous batching still pays off on a GPU:** 3.6× the throughput of static batching.
  First-token wait stays under 0.1 s up to 8 req/s, while static batching's climbs past 45 s.
- **vLLM is 7.7× faster under full load.** At light load (2 req/s) throughput is the same,
  206 vs 218 tok/s, because both keep up with arrivals. But each token takes 29 ms in kvserve
  against vLLM's 2 ms.

**Where the gap comes from.** A profile of one kvserve decode step for 64 sequences:
- The step takes **29 ms**, but the GPU is busy for only about **5.5 ms** of it.
- The rest is Python launching about **1,000 small CUDA kernels one at a time** (attention,
  norms, projections and RoPE for 24 layers).
- vLLM captures the decode step as **CUDA graphs**, replaying it with one launch, and uses
  fused paged-attention kernels. That is roughly the measured gap.

The HTTP layer costs kvserve more on top. Offline, the engine alone ran 64 sequences at about
2,200 tok/s; through the server it reached 650–850.

With 16 GiB of KV and up to 256 concurrent sequences
([chart](bench/results/rtx3090-full-gpu/summary.png),
[table](bench/results/rtx3090-full-gpu/summary.md)), vLLM reaches 9,924 tok/s against kvserve's
1,414.

**Caveat on the 16 GiB runs:** the benchmark client used `httpx`'s default limit of 100
connections, so both servers saw at most about 100 requests in flight. The high-load points of
that chart understate both engines. The 0.25 GiB runs above are unaffected, because the
servers' own 64-sequence cap was the limit there.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync
uv run kvserve serve            # downloads the model (~1 GB) on first run; listens on :8000
```

On a Linux machine with an NVIDIA GPU, install the CUDA build of PyTorch instead. The default
Linux install is CPU-only, which keeps CI downloads small.

```bash
uv venv && uv pip install --no-sources --torch-backend=auto -e .
.venv/bin/kvserve serve
```

```bash
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "messages": [{"role": "user", "content": "Explain a KV cache in one sentence."}],
  "max_tokens": 64, "stream": true
}'

curl localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}'

curl localhost:8000/metrics      # Prometheus: running/waiting seqs, KV usage, preemptions
```

Server options: `--engine continuous|static|naive`, `--device auto|cpu|mps|cuda`,
`--kv-gb` (KV-cache budget, default 1.0), `--max-model-len` (1024), `--max-num-seqs` (64),
`--host`, `--port`.

The API supports `/v1/completions` (string or token-id prompt), `/v1/chat/completions`,
streaming over SSE, `temperature`, `top_p`, `seed`, `max_tokens`, and up to 4 `stop`
strings, plus an `ignore_eos` extension used by the benchmark.

## Architecture

```mermaid
flowchart LR
    C[HTTP client] -->|POST, SSE stream| S[FastAPI server<br/>tokenize, chat template,<br/>stop strings, detokenize]
    S -->|prompt ids + params| A[AsyncLLMEngine<br/>engine thread, per-request queues]
    A --> E[LLMEngine.step]
    E --> SCH[Scheduler<br/>continuous or static]
    SCH <--> BM[Block manager<br/>paged, refcounted]
    E --> M[Qwen2 forward<br/>packed prefill + decode tokens]
    M <--> KV[(KV pool<br/>per layer: slots x heads x dim)]
    M --> SA[Sampler<br/>greedy, temperature, top-p, seeded]
    SA -->|new tokens| A
```

Each engine step works like this:

1. **Schedule.** The scheduler picks which sequences run this step and makes sure each has
   KV slots for its next token.
2. **Build metadata.** The engine packs every prefill token and every decode token into one
   flat batch and builds a slot mapping: where each new K/V vector goes in the pool, and which
   slots each decoding sequence reads.
3. **Forward.** One forward pass runs over the packed batch.
4. **Sample and emit.** The sampler draws one token per sequence. The async layer hands each
   token to the waiting HTTP stream.

### Paged KV cache

The KV cache is one flat tensor per layer, `[num_slots, kv_heads, head_dim]`. The block
manager splits slots into 16-token blocks and gives each sequence a block table, so a
sequence's cache need not be contiguous and a sequence holds only `ceil(len / 16)` blocks.
Blocks are refcounted, which supports `fork` (sharing a prefix copy-free).

The static and naive baselines use the same pool through a contiguous allocator that reserves
`max_model_len` slots per sequence, as a pre-paging server would. Since the attention code
and pool are shared, the benchmark difference comes from allocation and scheduling alone.

### Attention

- **Prefill** runs causal `scaled_dot_product_attention` per sequence on that step's own
  K/V. A prefill always starts at position 0, so it never needs to read the cache.
- **Decode** gathers each sequence's context from the pool with `index_select` into a padded
  `[batch, max_len]` tensor with a length mask.
- **Grouped-query attention** (14 query heads, 2 KV heads) folds each group's query heads
  into extra query rows, so K/V are never duplicated.

### Continuous batching and preemption

Every step, the continuous scheduler does the following:

1. **Extend running sequences.** It gives each running sequence a slot for its next token,
   oldest first.
2. **Preempt when blocks run out.** It evicts the newest sequence and frees its blocks. That
   sequence goes back to the front of the queue and is recomputed later, re-prefilling its
   prompt plus the tokens already generated.
3. **Admit waiting requests.** It admits new requests while all of these hold:
   - blocks remain above a small watermark;
   - running sequences stay under `max_num_seqs`;
   - the step's prefill tokens stay under `max_batched_tokens`.

   Nothing is admitted in a step that preempted.

Static batching admits a batch and runs it until every member finishes. Naive is static
batching with batch size 1.

## Correctness

The test suite (76 test cases) runs in CI on every push and pull request. Parity tests that
need the real model are marked `model` and run in a separate CI step with cached weights.

- **Model parity.**
  - A tiny random Qwen2 model matches Hugging Face `transformers` logits to 1e-4.
  - The real Qwen2.5-0.5B on CPU fp32 matches HF logits exactly.
  - Greedy generation of 32 tokens matches HF `generate()` token for token.
  - On a GPU (CUDA or Apple MPS) in fp16, greedy output matches CPU fp32 token for token.
- **Cache path.** Decoding one token through the paged cache gives the same logits as a full
  prefill, including when the cache slots are scattered.
- **Batching invariance.** Greedy outputs are identical for all three engines, for a sequence
  run alone or in a batch, and with heavy preemption forced by a tiny cache.
- **Allocator and lifecycle.**
  - The allocator is covered for alloc/free/fork refcounts and out-of-memory.
  - Aborting a request, or disconnecting a client mid-stream, frees its KV blocks.
- **API hardening.** Bad inputs return 400 and leave the engine serving the next request:
  out-of-vocab token ids, over-length prompts, NaN or degenerate temperature, out-of-range
  seeds, oversized stop lists. Unexpected internal errors return a generic 500 without
  leaking details.

```bash
uv run pytest -m "not model"   # fast: tiny random model, no download
uv run pytest -m model         # real-model parity (downloads Qwen2.5-0.5B)
```

## Benchmark methodology

`kvserve.bench.run` starts one server per engine and drives it with an open-loop client.

- **Arrivals.** Requests are sent on a Poisson schedule and never wait for earlier responses,
  so a slow server builds a queue just as it would in production. The "all at once" rate
  sends every request at t=0.
- **Workload.** Synthetic and seeded. Prompt lengths are lognormal with median 128 tokens
  (clipped to 16–512); output lengths are lognormal with median 96 (clipped to 16–384).
  `ignore_eos` makes every engine generate exactly the same number of tokens.
- **Equal memory.** Every engine gets the same 0.25 GiB KV budget, which is 21,845 token
  slots in fp16. The budget is deliberately small so memory, not compute, is the constraint
  being tested.
- **Measurement.**
  - Each run has 4 warmup requests, then 64 measured ones, repeated 3 times. The plot shows
    the mean and min–max.
  - TTFT and end-to-end latency are measured at the client.
  - TPOT is `(latency - TTFT) / (output_tokens - 1)`.
  - Peak concurrency comes from polling `/metrics`.

Reproduce:

```bash
uv sync --extra bench
uv run python -m kvserve.bench.run --out bench/results/my-machine --rates 0.5,1,2,inf
uv run python -m kvserve.bench.plot bench/results/my-machine
```

Any OpenAI-compatible server can run the same workload. `--server-cmd` takes a command
template, filled in with the run's port and KV budget. This is how the vLLM numbers were made:

```bash
uv run python -m kvserve.bench.run --out bench/results/my-machine --label vllm --server-cmd \
  "vllm serve Qwen/Qwen2.5-0.5B-Instruct --port {port} --kv-cache-memory-bytes {kv_bytes} \
   --max-model-len {max_model_len} --max-num-seqs {max_num_seqs} --no-enable-prefix-caching"
```

Token counts come from the usage report each server sends at the end of a stream
(`stream_options.include_usage`), since vLLM may pack several tokens into one chunk.

## Limitations

- **Not production-fast.** vLLM is 7.7× faster on the same GPU. kvserve's value is in showing
  how the design works, with measurements, not in raw speed.
- **Attention in PyTorch.** Decode attention gathers context with `index_select` and runs a
  padded batch. A fused paged-attention kernel would avoid materializing the gathered K/V.
- **Kernel-launch bound.** Each decode step launches about 1,000 kernels from Python. On the
  3090 the GPU sits idle for about 80% of a step.
- **Prefill interference.** A long prompt's prefill shares a step with every running decode,
  which raises TPOT for in-flight requests (visible at high load in the plot).
- **One model.** Only the Qwen2 architecture is implemented, single device, no tensor
  parallelism. No quantization.

## Roadmap

- CUDA graphs for the decode step, the measured bottleneck against vLLM.
- Raise the benchmark client's connection limit and rerun the 16 GiB comparison.
- A Triton paged-attention decode kernel.
- Prefix caching. Block refcounts and `fork` are already in place.
- Chunked prefill, to bound per-step prefill work and protect TPOT.

## License

MIT
