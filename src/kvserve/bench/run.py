"""Benchmark sweep: for each engine, start a server, replay the same seeded
workload at several request rates (with repeats), and save JSON results.

    python -m kvserve.bench.run --out bench/results/apple-m1
"""

import argparse
import asyncio
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

from kvserve.bench.client import run_benchmark
from kvserve.bench.metrics import summarize
from kvserve.bench.workload import make_workload


def hardware() -> str:
    if sys.platform == "darwin":
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        mem = (
            int(
                subprocess.run(
                    ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True
                ).stdout
            )
            // 2**30
        )
        return f"{chip}, {mem} GB unified memory"
    import torch

    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "no GPU"
    return f"{platform.processor() or platform.machine()}, {gpu}"


async def _poll_peaks(client: httpx.AsyncClient, peaks: dict, stop: asyncio.Event) -> None:
    while not stop.is_set():
        text = (await client.get("/metrics")).text
        for line in text.splitlines():
            if line.startswith("kvserve_"):
                name, value = line.split()
                key = name.removeprefix("kvserve_")
                peaks[key] = max(peaks.get(key, 0.0), float(value))
        await asyncio.sleep(0.1)


async def sweep(base_url: str, args) -> list[dict]:
    runs = []
    async with httpx.AsyncClient(base_url=base_url, timeout=None) as client:
        warm = make_workload(args.warmup, seed=999, out_median=16, out_clip=(8, 32))
        await run_benchmark(client, warm, rate=math.inf)
        for rate in args.rates:
            for rep in range(args.repeats):
                work = make_workload(args.num_requests, seed=rep)
                peaks: dict = {}
                stop = asyncio.Event()
                poller = asyncio.create_task(_poll_peaks(client, peaks, stop))
                results = await run_benchmark(client, work, rate=rate, seed=rep)
                stop.set()
                await poller
                summary = summarize(results)
                summary.update(
                    rate=rate,
                    repeat=rep,
                    peak_running=peaks.get("num_running", 0),
                    peak_kv_usage=peaks.get("kv_cache_usage", 0),
                    preemptions=peaks.get("num_preemptions", 0),
                )
                runs.append(summary)
                print(
                    f"  rate={rate:<5} rep={rep} {summary['output_tok_s']:7.1f} tok/s "
                    f"ttft_p99={summary['ttft_p99_s']:6.2f}s "
                    f"peak_running={summary['peak_running']:.0f}",
                    flush=True,
                )
    return runs


def serve(engine: str, args) -> subprocess.Popen:
    cmd = [
        sys.executable, "-m", "kvserve", "serve",
        "--engine", engine,
        "--kv-gb", str(args.kv_gb),
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", str(args.max_num_seqs),
        "--port", str(args.port),
    ]  # fmt: skip
    # The child keeps its own copy of the descriptor, so ours can close right away.
    with tempfile.NamedTemporaryFile(
        prefix=f"kvserve-{engine}-", suffix=".log", delete=False
    ) as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    proc.log_path = log.name
    for _ in range(300):
        try:
            if httpx.get(f"http://127.0.0.1:{args.port}/health").status_code == 200:
                return proc
        except httpx.TransportError:
            pass
        if proc.poll() is not None:
            raise RuntimeError(f"server for {engine} exited with {proc.returncode}")
        time.sleep(1)
    proc.kill()
    raise RuntimeError("server did not become healthy")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="kvserve.bench.run")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--engines", default="continuous,static,naive")
    p.add_argument(
        "--rates", default="0.5,1,2,4,inf", type=lambda s: [float(x) for x in s.split(",")]
    )
    p.add_argument("--num-requests", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--kv-gb", type=float, default=0.25)
    p.add_argument("--max-model-len", type=int, default=1024)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--port", type=int, default=8123)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    for engine in args.engines.split(","):
        print(f"[{engine}]", flush=True)
        proc = serve(engine, args)
        try:
            runs = asyncio.run(sweep(f"http://127.0.0.1:{args.port}", args))
        except Exception:
            print(f"server log ({proc.log_path}):", flush=True)
            print("".join(Path(proc.log_path).read_text().splitlines(True)[-40:]), flush=True)
            raise
        finally:
            proc.terminate()
            proc.wait()
        config = {k: v for k, v in vars(args).items() if k not in ("out", "engines")}
        result = {"engine": engine, "hardware": hardware(), "config": config, "runs": runs}
        (args.out / f"{engine}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
