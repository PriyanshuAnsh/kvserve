import json
from pathlib import Path

from tokenizers import Tokenizer as HFTokenizer

DEFAULT_SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


class Tokenizer:
    """Thin wrapper over the `tokenizers` library plus the Qwen2.5 chat template.

    `tokenizers` has no chat-template support, so the template is written out by
    hand (tool calling is not supported) and tested against `transformers`.
    """

    def __init__(self, tok: HFTokenizer, eos_token_ids: set[int]):
        self._tok = tok
        self.eos_token_ids = eos_token_ids

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "Tokenizer":
        model_dir = Path(model_dir)
        tok = HFTokenizer.from_file(str(model_dir / "tokenizer.json"))
        eos: set[int] = set()
        gen_cfg = model_dir / "generation_config.json"
        if gen_cfg.exists():
            ids = json.loads(gen_cfg.read_text()).get("eos_token_id", [])
            eos.update(ids if isinstance(ids, list) else [ids])
        for special in ("<|im_end|>", "<|endoftext|>"):
            if (tid := tok.token_to_id(special)) is not None:
                eos.add(tid)
        return cls(tok, eos)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)

    def apply_chat_template(self, messages: list[dict]) -> str:
        parts = []
        if not messages or messages[0]["role"] != "system":
            parts.append(f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n")
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)


class IncrementalDetokenizer:
    """Turns a token stream into text deltas without splitting UTF-8 characters.

    Byte-level BPE can emit half a character; until the rest arrives the decoded
    tail is U+FFFD, so the trailing replacement char is held back.
    """

    def __init__(self, tok: Tokenizer):
        self._tok = tok
        self._ids: list[int] = []
        self._emitted = ""

    @property
    def text(self) -> str:
        return self._emitted

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        text = self._tok.decode(self._ids)
        if text.endswith("�"):
            return ""
        delta = text[len(self._emitted) :]
        self._emitted = text
        return delta


class StopStringFilter:
    """Cuts a text stream at the first stop string, which is never emitted.

    Text that could still turn out to be the start of a stop string is held back
    until the next delta settles it, so a stop split across tokens is caught.
    """

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if s]
        self._hold = max((len(s) for s in self.stops), default=1) - 1
        self._text = ""
        self._emitted = 0

    def push(self, delta: str) -> tuple[str, bool]:
        """Returns (text safe to emit, whether a stop string was hit)."""
        self._text += delta
        hits = [
            i
            for s in self.stops
            if (i := self._text.find(s, max(0, self._emitted - self._hold))) >= 0
        ]
        if hits:
            out = self._text[self._emitted : min(hits)]
            self._emitted = min(hits)
            return out, True
        safe = max(self._emitted, len(self._text) - self._hold)
        out = self._text[self._emitted : safe]
        self._emitted = safe
        return out, False

    def flush(self) -> str:
        out = self._text[self._emitted :]
        self._emitted = len(self._text)
        return out
