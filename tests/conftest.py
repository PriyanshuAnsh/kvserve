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
    return path


@pytest.fixture(scope="session")
def real_model_dir():
    from kvserve.model.weights import resolve_model

    return resolve_model("Qwen/Qwen2.5-0.5B-Instruct")
