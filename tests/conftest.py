import pytest
import torch

TINY_CFG = dict(
    vocab_size=512,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=512,
    rope_theta=10000.0,
    rms_norm_eps=1e-6,
    tie_word_embeddings=True,
)


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    """A randomly initialised HF Qwen2 checkpoint saved as safetensors (no download)."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    hf = Qwen2ForCausalLM(Qwen2Config(**TINY_CFG)).eval()
    path = tmp_path_factory.mktemp("tiny-qwen2")
    hf.save_pretrained(path)
    _train_tiny_tokenizer().save(str(path / "tokenizer.json"))
    return path


def _train_tiny_tokenizer():
    """Byte-level BPE whose vocab fits the tiny model, with Qwen's special tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=TINY_CFG["vocab_size"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
    )
    text = ["the quick brown fox jumps over the lazy dog", "hello world, how are you?"] * 50
    tok.train_from_iterator(text, trainer)
    return tok


@pytest.fixture(scope="session")
def real_model_dir():
    from kvserve.model.weights import resolve_model

    return resolve_model("Qwen/Qwen2.5-0.5B-Instruct")


@pytest.fixture(scope="session")
def tiny_model(tiny_model_dir):
    from kvserve.model.weights import load_model

    return load_model(tiny_model_dir, device="cpu", dtype=torch.float32)


@pytest.fixture
def make_engine(tiny_model):
    """Build an engine of any kind over the shared tiny model (CPU fp32)."""
    from kvserve.engine import LLMEngine

    model, cfg = tiny_model

    def make(kind="continuous", **kw):
        kw.setdefault("kv_tokens", 4096)
        kw.setdefault("max_model_len", 256)
        kw.setdefault("eos_token_ids", set())
        return LLMEngine(model, cfg, kind=kind, device="cpu", dtype=torch.float32, **kw)

    return make


def prompts(n: int, seed: int = 0, lo: int = 3, hi: int = 40) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        length = int(torch.randint(lo, hi, (1,), generator=g))
        out.append(torch.randint(0, TINY_CFG["vocab_size"], (length,), generator=g).tolist())
    return out
