from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """The subset of a HuggingFace Qwen2 `config.json` the engine needs."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
    max_position_embeddings: int

    @classmethod
    def from_hf_dict(cls, d: dict) -> "ModelConfig":
        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_hidden_layers=d["num_hidden_layers"],
            num_attention_heads=d["num_attention_heads"],
            num_key_value_heads=d["num_key_value_heads"],
            head_dim=d.get("head_dim") or d["hidden_size"] // d["num_attention_heads"],
            rope_theta=float(d.get("rope_theta", 10000.0)),
            rms_norm_eps=float(d["rms_norm_eps"]),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
            max_position_embeddings=d["max_position_embeddings"],
        )

    @property
    def kv_bytes_per_token(self) -> int:
        """Bytes of K+V cache one token occupies across all layers, per byte of dtype."""
        return 2 * self.num_hidden_layers * self.num_key_value_heads * self.head_dim
