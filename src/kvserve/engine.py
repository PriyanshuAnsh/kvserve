"""The engine loop: schedule -> build a packed batch -> forward -> sample -> update."""

import itertools
import time
from dataclasses import dataclass

import torch

from kvserve.attention import AttnMetadata, KVPool
from kvserve.cache import BlockManager, ContiguousAllocator
from kvserve.config import ModelConfig
from kvserve.model.qwen2 import Qwen2Model
from kvserve.sampler import Sampler
from kvserve.scheduler import ContinuousScheduler, StaticScheduler
from kvserve.sequence import SamplingParams, Sequence

ENGINE_KINDS = ("naive", "static", "continuous")


@dataclass
class StepOutput:
    seq: Sequence
    token_id: int
    finished: bool


class LLMEngine:
    def __init__(
        self,
        model: Qwen2Model,
        cfg: ModelConfig,
        *,
        kind: str = "continuous",
        eos_token_ids: set[int],
        kv_tokens: int,
        max_model_len: int = 1024,
        max_num_seqs: int = 64,
        max_batched_tokens: int = 4096,
        block_size: int = 16,
        device="cpu",
        dtype: torch.dtype = torch.float16,
    ):
        if kind not in ENGINE_KINDS:
            raise ValueError(f"kind must be one of {ENGINE_KINDS}")
        if kv_tokens < max_model_len:
            raise ValueError("KV cache must hold at least one max_model_len sequence")
        self.model, self.cfg, self.kind = model, cfg, kind
        self.eos_token_ids = set(eos_token_ids)
        self.max_model_len = max_model_len
        self.device = device

        if kind == "continuous":
            allocator = BlockManager(kv_tokens // block_size, block_size)
            self.scheduler = ContinuousScheduler(
                allocator, max_num_seqs, max(max_batched_tokens, max_model_len)
            )
        else:
            allocator = ContiguousAllocator(kv_tokens // max_model_len, max_model_len)
            self.scheduler = StaticScheduler(allocator, 1 if kind == "naive" else max_num_seqs)
        if allocator.capacity_tokens < max_model_len:
            # Rounding to whole blocks can leave less than kv_tokens; a sequence that cannot
            # fit in an empty pool would wait forever and block the queue behind it.
            raise ValueError(
                f"KV cache holds {allocator.capacity_tokens} tokens after rounding to "
                f"{block_size}-token blocks; max_model_len is {max_model_len}"
            )
        self.kv = KVPool(cfg, allocator.capacity_tokens, device, dtype)
        self.sampler = Sampler()
        self._ids = itertools.count()
        self._seqs: dict[int, Sequence] = {}
        self.num_generated = 0

    def add_request(self, prompt_ids: list[int], params: SamplingParams) -> Sequence:
        self.validate_request(prompt_ids)
        seq = Sequence(next(self._ids), prompt_ids, params)
        self._seqs[seq.seq_id] = seq
        self.scheduler.add(seq)
        return seq

    def validate_request(self, prompt_ids: list[int]) -> None:
        """Raise ValueError for prompts the engine cannot serve. Reads only config."""
        if not prompt_ids:
            raise ValueError("prompt is empty")
        if len(prompt_ids) >= self.max_model_len:
            raise ValueError(
                f"prompt has {len(prompt_ids)} tokens; max_model_len is {self.max_model_len}"
            )
        vocab = self.cfg.vocab_size
        if not all(isinstance(t, int) and 0 <= t < vocab for t in prompt_ids):
            raise ValueError(f"prompt token ids must be ints in [0, {vocab})")

    def abort(self, seq_id: int) -> None:
        seq = self._seqs.pop(seq_id, None)
        if seq is None or seq.is_finished:
            return
        self.scheduler.abort(seq)
        seq.finish("abort")

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    @torch.inference_mode()
    def step(self) -> list[StepOutput]:
        batch = self.scheduler.schedule()
        if batch.is_empty:
            return []
        alloc = self.scheduler.allocator

        ids: list[int] = []
        pos: list[int] = []
        prefill_slots: list[list[int]] = []
        decode_ctx: list[list[int]] = []
        for seq in batch.prefills:
            n = seq.num_tokens
            ids += seq.all_ids
            pos += range(n)
            prefill_slots.append(alloc.slots(seq.seq_id, n))
        for seq in batch.decodes:
            p = seq.num_tokens - 1
            ids.append(seq.all_ids[-1])
            pos.append(p)
            decode_ctx.append(alloc.slots(seq.seq_id, p + 1))

        meta = AttnMetadata.build(prefill_slots, decode_ctx, self.device)
        logits = self.model(
            torch.tensor(ids, device=self.device),
            torch.tensor(pos, device=self.device),
            meta,
            self.kv,
        )
        tokens = self.sampler.sample(logits, batch.seqs)

        now = time.perf_counter()
        outputs = []
        for seq, tok in zip(batch.seqs, tokens, strict=True):
            if seq.is_finished:  # padding row of a static batch
                continue
            seq.output_ids.append(tok)
            self.num_generated += 1
            if seq.first_token_time is None:
                seq.first_token_time = now
            reason = self._finish_reason(seq, tok)
            if reason:
                seq.finish(reason)
                self.scheduler.on_finished(seq)
                self._seqs.pop(seq.seq_id, None)
            outputs.append(StepOutput(seq, tok, reason is not None))
        return outputs

    def _finish_reason(self, seq: Sequence, tok: int) -> str | None:
        if tok in self.eos_token_ids and not seq.params.ignore_eos:
            return "stop"
        if len(seq.output_ids) >= seq.params.max_tokens or seq.num_tokens >= self.max_model_len:
            return "length"
        return None

    def generate(self, prompts: list[list[int]], params: SamplingParams) -> list[list[int]]:
        """Offline helper: run prompts to completion, return output token ids in order."""
        seqs = [self.add_request(p, params) for p in prompts]
        while self.has_work():
            self.step()
        return [s.output_ids for s in seqs]

    def stats(self) -> dict:
        alloc = self.scheduler.allocator
        if isinstance(alloc, BlockManager):
            used = 1 - alloc.num_free_blocks / alloc.num_blocks
        else:
            used = 1 - alloc.num_free_seqs / alloc.num_seqs
        return {
            "num_running": len(self.scheduler.running),
            "num_waiting": len(self.scheduler.waiting),
            "kv_cache_usage": used,
            "num_preemptions": self.scheduler.num_preemptions,
            "num_generated_tokens": self.num_generated,
        }
