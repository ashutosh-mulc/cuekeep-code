"""Teacher forced passes over a fixed trace, and how far masking moves the next token predictions (E015).

A trace of T tokens is replayed in one pass over the prompt and the trace without its last token. Row P-1+s
is decode step s and predicts generated token s, so rows P-1 to P+T-2 give the trace's T next token
distributions. Nothing is sampled, so the masked and unmasked passes see the same text and differ only by the
mask's effect.

The final hidden states are kept rather than the logits, and the comparison runs through the output layer in
chunks, so a trace of 8,000 tokens never needs all logits in memory at once."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .capture import pad_like_input_ids


def tf_kwargs(inputs: Dict[str, Tensor], ids: Sequence[int]) -> Dict[str, Tensor]:
    """Model kwargs for the pass over prompt + ids[:-1] (the last generated token is predicted, never read)."""
    base = inputs["input_ids"]
    extra = torch.tensor([list(ids)[:-1]], dtype=base.dtype, device=base.device)
    return pad_like_input_ids(dict(inputs), torch.cat([base, extra], dim=1))


@torch.no_grad()
def final_hidden(model, kwargs: Dict[str, Tensor], prompt_len: int, n_steps: int, policy=None,
                 observers: Sequence = ()) -> Tensor:
    """The final normalised hidden states of the first n_steps decode steps, [n_steps, d], under `policy` (None for
    no mask)."""
    from ..conditions.masking import VisualKeyMasking

    with VisualKeyMasking(model, policy, observers):
        h = model.model(**kwargs, use_cache=False).last_hidden_state
    rows = h[0, prompt_len - 1:prompt_len - 1 + n_steps]
    if rows.shape[0] != n_steps:
        raise ValueError(f"the pass gave {rows.shape[0]} decode rows, expected {n_steps}")
    return rows


@torch.no_grad()
def compare(lm_head, h_ref: Tensor, h: Tensor, ids: Sequence[int], chunk: int = 512) -> Tuple[Tensor, Tensor]:
    """For each step: the KL divergence of the other pass from the reference, in nats, and the change in log
    probability of the trace's own token. Both as float64 tensors of length T on the CPU."""
    tgt = torch.as_tensor(list(ids), device=h.device)
    kl, dlp = [], []
    for a in range(0, h.shape[0], chunk):
        b = min(h.shape[0], a + chunk)
        lr = torch.log_softmax(lm_head(h_ref[a:b]).float(), dim=-1)
        lc = torch.log_softmax(lm_head(h[a:b]).float(), dim=-1)
        kl.append((lr.exp() * (lr - lc)).sum(-1).clamp_min(0.0))
        t = tgt[a:b, None]
        dlp.append((lc.gather(1, t) - lr.gather(1, t))[:, 0])
    return torch.cat(kl).double().cpu(), torch.cat(dlp).double().cpu()


@torch.no_grad()
def argmax_agreement(lm_head, h_ref: Tensor, ids: Sequence[int], chunk: int = 512) -> float:
    """The share of steps where the unmasked pass picks the trace's own token. It is 1.0 when greedy decoding is
    reproduced exactly, and lower when a near tie went the other way in the process that wrote the trace."""
    tgt = torch.as_tensor(list(ids), device=h_ref.device)
    hits = 0
    for a in range(0, h_ref.shape[0], chunk):
        b = min(h_ref.shape[0], a + chunk)
        hits += int((lm_head(h_ref[a:b]).argmax(-1) == tgt[a:b]).sum())
    return hits / max(1, h_ref.shape[0])


def layer_set(spec: Sequence[float], n_layers: int) -> Tuple[int, ...]:
    """The layers for a fraction range (lo, hi) of the network's depth, so the same definition works for the 36
    layer model and the tiny test model. An empty set is an error."""
    lo, hi = float(spec[0]), float(spec[1])
    if not 0.0 <= lo < hi <= 1.0:
        raise ValueError(f"layer fractions must satisfy 0 <= lo < hi <= 1, got {spec}")
    a, b = round(lo * n_layers), round(hi * n_layers)
    if b <= a:
        raise ValueError(f"layer fractions {spec} select no layer of {n_layers}")
    return tuple(range(a, b))


def think_end_of(ids: Sequence[int], close_id: Optional[int]) -> Optional[int]:
    """Index of </think> in the trace, or None (no tokenizer id, or thinking never closed)."""
    if close_id is None:
        return None
    ids = list(ids)
    return ids.index(close_id) if close_id in ids else None
