import pytest
import torch
from conftest import prompts

from kvserve.sequence import SamplingParams

GREEDY = SamplingParams(max_tokens=12, temperature=0.0, ignore_eos=True)


def solo_outputs(engine_factory, ps, params=GREEDY):
    return [engine_factory("naive").generate([p], params)[0] for p in ps]


def test_continuous_batch_matches_solo(make_engine):
    ps = prompts(6)
    assert make_engine("continuous").generate(ps, GREEDY) == solo_outputs(make_engine, ps)


@pytest.mark.parametrize("kind", ["naive", "static", "continuous"])
def test_every_engine_kind_agrees(make_engine, kind):
    ps = prompts(5, seed=1)
    assert make_engine(kind, max_num_seqs=3).generate(ps, GREEDY) == solo_outputs(make_engine, ps)


def test_preemption_recomputes_without_changing_outputs(make_engine):
    ps = prompts(6, seed=2, lo=8, hi=16)
    params = SamplingParams(max_tokens=40, temperature=0.0, ignore_eos=True)
    engine = make_engine("continuous", kv_tokens=128, max_model_len=64)
    out = engine.generate(ps, params)
    assert engine.stats()["num_preemptions"] > 0
    assert out == solo_outputs(make_engine, ps, params)


def test_abort_frees_kv(make_engine):
    engine = make_engine("continuous")
    total = engine.scheduler.allocator.num_free_blocks
    seq = engine.add_request(prompts(1)[0], GREEDY)
    engine.step()
    assert engine.scheduler.allocator.num_free_blocks < total
    engine.abort(seq.seq_id)
    assert seq.finish_reason == "abort"
    assert engine.scheduler.allocator.num_free_blocks == total
    assert not engine.has_work()


def test_abort_of_waiting_request(make_engine):
    engine = make_engine("continuous")
    seq = engine.add_request([1, 2, 3], GREEDY)
    engine.abort(seq.seq_id)
    assert seq.finish_reason == "abort" and not engine.has_work()


@pytest.mark.parametrize("kind", ["naive", "static", "continuous"])
def test_prompt_too_long_is_rejected(make_engine, kind):
    engine = make_engine(kind, max_model_len=32)
    with pytest.raises(ValueError):
        engine.add_request(list(range(32)), GREEDY)
    assert not engine.has_work()


def test_generation_stops_at_max_model_len(make_engine):
    engine = make_engine("continuous", max_model_len=20)
    seq = engine.add_request(list(range(15)), SamplingParams(max_tokens=100, ignore_eos=True))
    while engine.has_work():
        engine.step()
    assert seq.finish_reason == "length"
    assert len(seq.prompt_ids) + len(seq.output_ids) == 20


def test_eos_token_stops_generation(make_engine):
    p = prompts(1)[0]
    first = make_engine().generate([p], GREEDY)[0][0]
    engine = make_engine(eos_token_ids={first})
    seq = engine.add_request(p, SamplingParams(max_tokens=10, temperature=0.0))
    while engine.has_work():
        engine.step()
    assert seq.finish_reason == "stop" and seq.output_ids == [first]


def test_static_batch_admits_new_requests_only_when_batch_drains(make_engine):
    engine = make_engine("static", max_num_seqs=4)
    a = engine.add_request(
        [1, 2, 3], SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True)
    )
    b = engine.add_request([4, 5], SamplingParams(max_tokens=6, temperature=0.0, ignore_eos=True))
    engine.step()  # prefill a+b
    late = engine.add_request([6, 7], GREEDY)
    while not b.is_finished:
        engine.step()
        assert late.output_ids == []  # waits for the whole batch
    assert a.is_finished and len(a.output_ids) == 2  # padding steps did not extend a
    engine.step()
    assert len(late.output_ids) == 1


@pytest.mark.model
def test_real_greedy_32_tokens_match_hf(real_model_dir):
    from transformers import AutoModelForCausalLM

    from kvserve.engine import LLMEngine
    from kvserve.model.weights import load_model
    from kvserve.tokenizer import Tokenizer

    tok = Tokenizer.from_model_dir(real_model_dir)
    ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": "Name three planets."}]))
    model, cfg = load_model(real_model_dir, "cpu", torch.float32)
    engine = LLMEngine(
        model,
        cfg,
        kind="continuous",
        device="cpu",
        dtype=torch.float32,
        eos_token_ids=set(),
        kv_tokens=1024,
        max_model_len=512,
    )
    ours = engine.generate([ids], SamplingParams(max_tokens=32, temperature=0.0, ignore_eos=True))[
        0
    ]

    hf = AutoModelForCausalLM.from_pretrained(real_model_dir, dtype=torch.float32).eval()
    # plain greedy: override the checkpoint's generation_config (repetition_penalty=1.1, ...)
    ref = hf.generate(
        torch.tensor([ids]),
        max_new_tokens=32,
        min_new_tokens=32,
        do_sample=False,
        repetition_penalty=1.0,
        top_k=None,
        top_p=None,
        temperature=None,
    )
    assert ours == ref[0, len(ids) :].tolist()


@pytest.mark.parametrize("bad", [[1, -1, 2], [1, 10**9], [1, 2.5]])
def test_out_of_vocab_prompt_tokens_are_rejected(make_engine, bad):
    engine = make_engine()
    with pytest.raises(ValueError):
        engine.add_request(bad, GREEDY)
    assert not engine.has_work()


def _gpu_available(device: str) -> bool:
    return torch.cuda.is_available() if device == "cuda" else torch.backends.mps.is_available()


@pytest.mark.model
@pytest.mark.parametrize("gpu", ["mps", "cuda"])
def test_gpu_fp16_greedy_prefix_matches_cpu_fp32(real_model_dir, gpu):
    if not _gpu_available(gpu):
        pytest.skip(f"needs {gpu}")
    from kvserve.engine import LLMEngine
    from kvserve.model.weights import load_model
    from kvserve.tokenizer import Tokenizer

    tok = Tokenizer.from_model_dir(real_model_dir)
    ps = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": q}]))
        for q in ["Name three planets.", "What is the boiling point of water?", "Say hi."]
    ]
    params = SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True)
    outs = {}
    for device, dtype in [("cpu", torch.float32), (gpu, torch.float16)]:
        model, cfg = load_model(real_model_dir, device, dtype)
        engine = LLMEngine(
            model,
            cfg,
            kind="continuous",
            device=device,
            dtype=dtype,
            eos_token_ids=set(),
            kv_tokens=2048,
            max_model_len=512,
        )
        outs[device] = engine.generate(ps, params)
    assert outs[gpu] == outs["cpu"]


def test_kv_pool_smaller_than_max_model_len_after_block_rounding_is_rejected(make_engine):
    # 40 slots round down to 2 blocks of 16 = 32 usable slots, which cannot hold
    # one 40-token sequence; the engine must refuse to start rather than hang.
    with pytest.raises(ValueError, match="max_model_len"):
        make_engine("continuous", kv_tokens=40, max_model_len=40, block_size=16)


def test_block_aligned_pool_of_exactly_max_model_len_serves_a_long_prompt(make_engine):
    engine = make_engine("continuous", kv_tokens=48, max_model_len=48, block_size=16)
    out = engine.generate([list(range(1, 36))], SamplingParams(max_tokens=20, temperature=0))
    assert len(out[0]) == 48 - 35
