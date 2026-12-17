import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from kvserve.config import ModelConfig
from kvserve.model.qwen2 import Qwen2Model

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def resolve_model(name_or_path: str = DEFAULT_MODEL) -> Path:
    """A local checkpoint directory, or a HF repo id downloaded to the HF cache."""
    path = Path(name_or_path)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    )


def load_config(model_dir: Path) -> ModelConfig:
    return ModelConfig.from_hf_dict(json.loads((Path(model_dir) / "config.json").read_text()))


def load_model(
    model_dir: Path, device="cpu", dtype=torch.float16
) -> tuple[Qwen2Model, ModelConfig]:
    cfg = load_config(model_dir)
    state: dict[str, torch.Tensor] = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        state.update(load_file(f))
    state = {k.removeprefix("model."): v.to(dtype) for k, v in state.items()}
    if cfg.tie_word_embeddings:
        state.pop("lm_head.weight", None)

    with torch.device("meta"):
        model = Qwen2Model(cfg)
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval(), cfg
