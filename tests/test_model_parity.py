import pytest
import torch

from kvserve.attention import AttnMetadata, KVPool
from kvserve.model.weights import load_model


def full_logits(model, cfg, ids: list[int]) -> torch.Tensor:
    """Run one prefill of `ids` through our model and return logits for every position."""
    kv = KVPool(cfg, num_slots=len(ids), device="cpu", dtype=torch.float32)
    meta = AttnMetadata.build(prefills=[list(range(len(ids)))], decodes=[], device="cpu")
    with torch.no_grad():
        return model(torch.tensor(ids), torch.arange(len(ids)), meta, kv, all_logits=True)


def hf_logits(model_dir, ids: list[int]) -> torch.Tensor:
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    with torch.no_grad():
        return hf(torch.tensor([ids])).logits[0]


def test_tiny_logits_match_hf(tiny_model_dir):
    ids = [3, 17, 99, 250, 7, 1, 400, 42, 42, 8]
    model, cfg = load_model(tiny_model_dir, device="cpu", dtype=torch.float32)
    ours = full_logits(model, cfg, ids)
    ref = hf_logits(tiny_model_dir, ids)
    assert ours.shape == ref.shape
    assert (ours - ref).abs().max().item() <= 1e-4


@pytest.mark.model
def test_real_logits_match_hf(real_model_dir):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(real_model_dir / "tokenizer.json"))
    ids = tok.encode("The capital of France is Paris, and the capital of Japan is").ids
    model, cfg = load_model(real_model_dir, device="cpu", dtype=torch.float32)
    ours = full_logits(model, cfg, ids)
    ref = hf_logits(real_model_dir, ids)
    assert (ours - ref).abs().max().item() <= 1e-4 * max(1.0, ref.abs().max().item())


def test_decode_step_matches_full_prefill(tiny_model):
    """Prefill n tokens, decode token n+1 through the cache: its logits must equal
    the last-position logits of a single prefill over all n+1 tokens."""
    model, cfg = tiny_model
    ids = [5, 9, 300, 77, 12, 6, 401, 2]
    expected = full_logits(model, cfg, ids)[-1]

    kv = KVPool(cfg, num_slots=32, device="cpu", dtype=torch.float32)
    slots = list(range(10, 10 + len(ids)))  # non-zero offset: catches slot/position mixups
    prefill = AttnMetadata.build(prefills=[slots[:-1]], decodes=[], device="cpu")
    decode = AttnMetadata.build(prefills=[], decodes=[slots], device="cpu")
    n = len(ids) - 1
    with torch.no_grad():
        model(torch.tensor(ids[:-1]), torch.arange(n), prefill, kv)
        got = model(torch.tensor(ids[-1:]), torch.tensor([n]), decode, kv)[0]
    assert (got - expected).abs().max().item() <= 1e-4
