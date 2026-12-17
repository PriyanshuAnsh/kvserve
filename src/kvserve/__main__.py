import argparse
import logging

import torch

from kvserve.engine import ENGINE_KINDS, LLMEngine
from kvserve.model.weights import DEFAULT_MODEL, load_model, resolve_model
from kvserve.tokenizer import Tokenizer


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_engine(args) -> tuple[LLMEngine, Tokenizer]:
    device = pick_device(args.device)
    dtype = torch.float32 if device == "cpu" else torch.float16
    model_dir = resolve_model(args.model)
    model, cfg = load_model(model_dir, device, dtype)
    tok = Tokenizer.from_model_dir(model_dir)
    elem = torch.tensor([], dtype=dtype).element_size()
    kv_tokens = int(args.kv_gb * 2**30) // (cfg.kv_bytes_per_token * elem)
    engine = LLMEngine(
        model,
        cfg,
        kind=args.engine,
        eos_token_ids=tok.eos_token_ids,
        kv_tokens=kv_tokens,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        device=device,
        dtype=dtype,
    )
    logging.getLogger("kvserve").info(
        "engine=%s device=%s dtype=%s kv_tokens=%d", args.engine, device, dtype, kv_tokens
    )
    return engine, tok


def add_engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=DEFAULT_MODEL, help="HF repo id or local checkpoint dir")
    p.add_argument("--engine", choices=ENGINE_KINDS, default="continuous")
    p.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    p.add_argument("--kv-gb", type=float, default=1.0, help="KV-cache memory budget (GiB)")
    p.add_argument("--max-model-len", type=int, default=1024)
    p.add_argument("--max-num-seqs", type=int, default=64)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="kvserve")
    sub = parser.add_subparsers(dest="cmd", required=True)
    serve = sub.add_parser("serve", help="run the OpenAI-compatible HTTP server")
    add_engine_args(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.cmd == "serve":
        import uvicorn

        from kvserve.async_engine import AsyncLLMEngine
        from kvserve.server import create_app

        engine, tok = build_engine(args)
        aengine = AsyncLLMEngine(engine)
        aengine.start()
        try:
            uvicorn.run(create_app(aengine, tok, args.model), host=args.host, port=args.port)
        finally:
            aengine.stop()


if __name__ == "__main__":
    main()
