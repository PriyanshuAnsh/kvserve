import torch

from kvserve.sampler import Sampler
from kvserve.sequence import SamplingParams, Sequence


def seq(**params) -> Sequence:
    return Sequence(seq_id=0, prompt_ids=[1], params=SamplingParams(**params))


def test_greedy_picks_argmax_regardless_of_top_p():
    logits = torch.tensor([[0.1, 3.0, 2.9, -1.0]])
    assert Sampler().sample(logits, [seq(temperature=0.0, top_p=0.1)]) == [1]


def test_same_seed_gives_same_samples():
    logits = torch.zeros(1, 1000)
    a = [Sampler().sample(logits, [s])[0] for s in [seq(seed=7)] for _ in range(20)]
    b = [Sampler().sample(logits, [s])[0] for s in [seq(seed=7)] for _ in range(20)]
    assert a == b
    assert len(set(a)) > 1  # actually sampling, not argmax


def test_top_p_keeps_only_the_nucleus():
    logits = torch.tensor([[10.0, 0.0, 0.0, 0.0]])  # token 0 holds ~99.99% mass
    s = seq(temperature=1.0, top_p=0.5, seed=1)
    assert {Sampler().sample(logits, [s])[0] for _ in range(50)} == {0}


def test_mixed_batch_greedy_and_sampled_rows():
    logits = torch.tensor([[0.0, 5.0, 0.0], [5.0, 0.0, 0.0]])
    out = Sampler().sample(logits, [seq(temperature=0.0), seq(temperature=0.7, top_p=0.01, seed=3)])
    assert out == [1, 0]


import math  # noqa: E402

import pytest  # noqa: E402


@pytest.mark.parametrize(
    "bad",
    [
        dict(temperature=1e-30),
        dict(temperature=math.inf),
        dict(temperature=math.nan),
        dict(top_p=math.nan),
        dict(max_tokens=0),
    ],
)
def test_degenerate_sampling_params_are_rejected(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)


def test_sampling_survives_extreme_logits():
    logits = torch.tensor([[1e4, -1e4, 0.0]])
    assert Sampler().sample(logits, [seq(temperature=1e-5, seed=0)]) == [0]


@pytest.mark.parametrize("seed", [-1, 2**64, 2**70])
def test_out_of_range_seed_is_rejected(seed):
    with pytest.raises(ValueError):
        SamplingParams(seed=seed)
