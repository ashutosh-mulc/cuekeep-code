"""An independent float64 attention for the text layers of a Qwen3-VL model, for testing masking hooks.

`ReferenceAttention(model, hide)` replaces ALL_ATTENTION_FUNCTIONS["sdpa"] while active. For every text
layer it computes softmax(scale · q kᵀ) v from scratch in float64, with an explicit causal mask and the
extra keys `hide(layer, query_positions, L)` returns (bool [n, L], or None for none). The vision tower is
passed through to the model's own kernel.
"""
from __future__ import annotations

import torch

from ..analysis.capture import _text_attention_modules


class ReferenceAttention:
    def __init__(self, model, hide):
        self.layer_of = {id(m): l for l, m in _text_attention_modules(model).items()}
        self.hide = hide

    def __enter__(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        self.reg, base = ALL_ATTENTION_FUNCTIONS, ALL_ATTENTION_FUNCTIONS["sdpa"]
        self._had_local = "sdpa" in ALL_ATTENTION_FUNCTIONS._local_mapping
        self._prev = ALL_ATTENTION_FUNCTIONS._local_mapping.get("sdpa")

        def ref(module, query, key, value, attention_mask, scaling=None, **kw):
            layer = self.layer_of.get(id(module))
            if layer is None:
                return base(module, query, key, value, attention_mask, scaling=scaling, **kw)
            dev = query.device
            dt = torch.float64 if dev.type != "mps" else torch.float32        # MPS has no float64
            q, k, v = query[0].to(dt), key[0].to(dt), value[0].to(dt)
            H, n, _ = q.shape
            kvh, L, _ = k.shape
            kk, vv = k.repeat_interleave(H // kvh, 0), v.repeat_interleave(H // kvh, 0)
            qpos = torch.arange(L - n, L, device=dev)
            blocked = torch.arange(L, device=dev)[None, :] > qpos[:, None]
            h = self.hide(layer, qpos.cpu(), L)
            if h is not None:
                blocked = blocked | h.to(dev)
            att = torch.softmax((scaling * q @ kk.transpose(-1, -2)).masked_fill(blocked[None], float("-inf")), -1)
            return (att @ vv).transpose(0, 1)[None].to(query.dtype), None

        ALL_ATTENTION_FUNCTIONS["sdpa"] = ref
        return self

    def __exit__(self, *exc):
        if self._had_local:
            self.reg["sdpa"] = self._prev
        else:
            del self.reg["sdpa"]
