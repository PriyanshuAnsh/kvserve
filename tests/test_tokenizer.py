import pytest

from kvserve.tokenizer import IncrementalDetokenizer, Tokenizer

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def tok(real_model_dir):
    return Tokenizer.from_model_dir(real_model_dir)


@pytest.fixture(scope="module")
def hf_tok(real_model_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(real_model_dir)


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "Hi there"}],
        [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "user", "content": "And 3+3?"},
        ],
    ],
)
def test_chat_template_matches_hf(tok, hf_tok, messages):
    expected = hf_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert tok.apply_chat_template(messages) == expected


def test_eos_ids_include_im_end(tok):
    assert tok.encode("<|im_end|>")[0] in tok.eos_token_ids


def test_incremental_detokenizer_reassembles_multibyte_text(tok):
    text = "naïve café — 東京 🚀 done"
    ids = tok.encode(text)
    detok = IncrementalDetokenizer(tok)
    pieces = [detok.push(i) for i in ids]
    assert "".join(pieces) == tok.decode(ids) == text
    assert all("�" not in p for p in pieces)
