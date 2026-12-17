import torch

from kvserve.sequence import Sequence


class Sampler:
    """Greedy rows are an argmax on the device; sampled rows go to the CPU so each
    request's seeded generator makes its output reproducible."""

    def sample(self, logits: torch.Tensor, seqs: list[Sequence]) -> list[int]:
        out = logits.argmax(dim=-1).tolist()
        for i, seq in enumerate(seqs):
            p = seq.params
            if p.temperature == 0:
                continue
            probs = torch.softmax(logits[i].float().cpu() / p.temperature, dim=-1)
            if p.top_p < 1.0:
                probs = _top_p_filter(probs, p.top_p)
            out[i] = int(torch.multinomial(probs, 1, generator=seq.generator))
        return out


def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_probs, order = probs.sort(descending=True)
    # keep a token if the mass *before* it is still below top_p (always keeps the top one)
    keep = (sorted_probs.cumsum(-1) - sorted_probs) < top_p
    filtered = torch.zeros_like(probs)
    filtered[order[keep]] = sorted_probs[keep]
    return filtered / filtered.sum()
