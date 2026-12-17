"""KV storage and attention over packed batches.

Every engine (naive, static, continuous) stores K/V in the same flat pool of
*slots*: one slot holds one token's K and V for one layer. Engines differ only
in how they hand out slots. A paged engine gives a sequence 16-slot blocks on
demand; the baselines reserve `max_model_len` contiguous slots per sequence.

A forward step works on a packed token batch: all prefill tokens first (one
run per sequence), then one token per decoding sequence.

- Prefill attention needs no cache reads: prefills always start at position 0
  (no prefix caching / chunked prefill), so causal attention over the step's
  own K/V is exact.
- Decode attention gathers each sequence's context K/V from the pool by slot
  index into a padded [B, Lmax] batch and masks the padding.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from kvserve.config import ModelConfig


class KVPool:
    def __init__(self, cfg: ModelConfig, num_slots: int, device, dtype: torch.dtype):
        shape = (num_slots, cfg.num_key_value_heads, cfg.head_dim)
        self.num_slots = num_slots
        self.k = [
            torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.num_hidden_layers)
        ]
        self.v = [
            torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.num_hidden_layers)
        ]

    def write(self, layer: int, slots: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        self.k[layer].index_copy_(0, slots, k)
        self.v[layer].index_copy_(0, slots, v)

    def gather(self, layer: int, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """K/V at slot indices `idx` [B, L] -> two [B, L, KVH, D] tensors.
        index_select on a flat index is much faster than advanced indexing on MPS."""
        flat = idx.reshape(-1)
        shape = (*idx.shape, *self.k[layer].shape[1:])
        return (
            self.k[layer].index_select(0, flat).view(shape),
            self.v[layer].index_select(0, flat).view(shape),
        )


@dataclass
class AttnMetadata:
    slot_mapping: torch.Tensor  # [T] pool slot each token's K/V is written to
    prefill_lens: list[int]  # token count of each prefill sequence, in batch order
    decode_ctx_idx: torch.Tensor | None  # [Bd, Lmax] context slots per decode seq
    decode_ctx_mask: torch.Tensor | None  # [Bd, Lmax] True where the slot is real
    logits_idx: torch.Tensor  # [B] index of each sequence's last token in the batch

    @property
    def num_prefill_tokens(self) -> int:
        return sum(self.prefill_lens)

    @classmethod
    def build(cls, prefills: list[list[int]], decodes: list[list[int]], device) -> "AttnMetadata":
        """`prefills[i]` = slots for sequence i's prompt tokens (positions 0..n-1).
        `decodes[j]` = slots of sequence j's whole context; the last one is where
        the token being decoded this step is written."""
        slot_mapping: list[int] = []
        logits_idx: list[int] = []
        for slots in prefills:
            slot_mapping.extend(slots)
            logits_idx.append(len(slot_mapping) - 1)
        for ctx in decodes:
            slot_mapping.append(ctx[-1])
            logits_idx.append(len(slot_mapping) - 1)

        ctx_idx = ctx_mask = None
        if decodes:
            lmax = max(len(c) for c in decodes)
            padded = [c + [0] * (lmax - len(c)) for c in decodes]
            ctx_idx = torch.tensor(padded, dtype=torch.long, device=device)
            lens = torch.tensor([len(c) for c in decodes], device=device)
            ctx_mask = torch.arange(lmax, device=device)[None, :] < lens[:, None]

        return cls(
            slot_mapping=torch.tensor(slot_mapping, dtype=torch.long, device=device),
            prefill_lens=[len(s) for s in prefills],
            decode_ctx_idx=ctx_idx,
            decode_ctx_mask=ctx_mask,
            logits_idx=torch.tensor(logits_idx, dtype=torch.long, device=device),
        )


def attention(
    q: torch.Tensor,  # [T, H, D]
    k: torch.Tensor,  # [T, KVH, D]
    v: torch.Tensor,  # [T, KVH, D]
    meta: AttnMetadata,
    kv: KVPool,
    layer: int,
) -> torch.Tensor:  # [T, H, D]
    kv.write(layer, meta.slot_mapping, k, v)
    groups = q.shape[1] // k.shape[1]
    out = torch.empty_like(q)

    start = 0
    for n in meta.prefill_lens:
        qs = q[start : start + n].transpose(0, 1)  # [H, n, D]
        ks = k[start : start + n].transpose(0, 1).repeat_interleave(groups, dim=0)
        vs = v[start : start + n].transpose(0, 1).repeat_interleave(groups, dim=0)
        out[start : start + n] = F.scaled_dot_product_attention(
            qs, ks, vs, is_causal=True
        ).transpose(0, 1)
        start += n

    if meta.decode_ctx_idx is not None:
        # GQA without copying K/V per query head: the `groups` query heads that
        # share a KV head become `groups` query rows against that one KV head.
        bd, n_kv, d = q.shape[0] - start, k.shape[1], q.shape[2]
        qd = q[start:].view(bd, n_kv, groups, d)  # [Bd, KVH, G, D]
        kd, vd = kv.gather(layer, meta.decode_ctx_idx)  # [Bd, Lmax, KVH, D]
        mask = meta.decode_ctx_mask[:, None, None, :]  # [Bd, 1, 1, Lmax]
        od = F.scaled_dot_product_attention(
            qd, kd.transpose(1, 2), vd.transpose(1, 2), attn_mask=mask
        )
        out[start:] = od.reshape(bd, n_kv * groups, d)
    return out
