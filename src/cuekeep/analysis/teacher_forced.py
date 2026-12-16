"""Teacher-forced passes over a fixed trace, and how far a masked pass's next-token predictions move (E015).

A trace of T generated tokens is replayed as one pass over prompt + trace[:T−1]. Row P−1+s is decode step s,
which predicts generated token s (masking.py's convention), so rows P−1 … P+T−2 give the T next-token
distributions of the trace. Nothing is sampled, so a masked and an unmasked pass see the same text: their
difference is the mask's effect on the predictions, with no run-to-run divergence of the trace itself (Q26).

The final hidden states are kept, not the logits: KL and the reference tokens' log-probabilities are computed
from them through the LM head in chunks, in float32, so a 8k-token trace never holds [T, vocab] at once.
"""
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
    """Final-norm hidden states of decode steps 0 … n_steps−1, [n_steps, d], under `policy` (None: unmasked)."""
    from ..conditions.masking import VisualKeyMasking

    with VisualKeyMasking(model, policy, observers):
        h = model.model(**kwargs, use_cache=False).last_hidden_state
    rows = h[0, prompt_len - 1:prompt_len - 1 + n_steps]
    if rows.shape[0] != n_steps:
        raise ValueError(f"the pass gave {rows.shape[0]} decode rows, expected {n_steps}")
    return rows


@torch.no_grad()
def compare(lm_head, h_ref: Tensor, h: Tensor, ids: Sequence[int], chunk: int = 512) -> Tuple[Tensor, Tensor]:
    """Per step: KL(p_ref ‖ p) in nats, and log p(token) − log p_ref(token) for the trace's own token.

    Both from the same LM head, in float32; returned on the CPU as float64 [T] each."""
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
    """Share of steps whose unmasked argmax is the trace's own token (1.0 when the pass reproduces greedy decoding
    exactly; below 1 where the trace was generated in another process and a near-tie fell the other way)."""
    tgt = torch.as_tensor(list(ids), device=h_ref.device)
    hits = 0
    for a in range(0, h_ref.shape[0], chunk):
        b = min(h_ref.shape[0], a + chunk)
        hits += int((lm_head(h_ref[a:b]).argmax(-1) == tgt[a:b]).sum())
    return hits / max(1, h_ref.shape[0])


def layer_set(spec: Sequence[float], n_layers: int) -> Tuple[int, ...]:
    """Layers [round(lo·n), round(hi·n)) for a fraction pair (lo, hi): the same set definition on the 36-layer
    model and on the tiny test model. Empty sets are refused."""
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
