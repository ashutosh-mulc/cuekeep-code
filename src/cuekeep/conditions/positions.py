"""Renumber the position ids of the image tokens that FastV keeps (E027).

FastV here hides the dropped image tokens with a mask, so every kept token still carries the position id it had
in the full image. This module changes those ids from the first pruned layer on and leaves the kept set and the
mask alone. The layers below it, which include FastV's ranking layer, see the original ids.

The ids are (t, h, w) triples. In Qwen3-VL and GLM-4.1V every image token has t = s, h = s + row and
w = s + column, where s is the position of the first image token, and the text after the image starts at
s + max(H, W) for an H x W token grid. Each prompt is checked against this before anything is changed.

Modes
    renum_seq   the k kept tokens are numbered like a piece of text: (s+j, s+j, s+j) for j = 0..k-1. The text
                after the image continues at s + k.
    renum_grid  t stays s. h is the rank of the token's row among the rows that keep a token, and w is the
                token's rank among the kept tokens of its row. The kept tokens are packed to the left and up.
                The text starts after the packed grid, by the model's own rule.
    shift_only  the image tokens keep their original ids and the text starts where renum_seq starts it. It
                separates the effect of moving the text from that of renumbering the image.

Moving the text shifts every later position by one constant, both in the prompt and in the generated tokens."""

from __future__ import annotations

from typing import Self

import torch
from torch import Tensor

from ..analysis.capture import _text_attention_modules

MODES = ("renum_seq", "renum_grid", "shift_only")


def renumbered(keep: Tensor, grid_h: int, grid_w: int, mode: str) -> tuple[Tensor, int, dict[str, int]]:
    """The new ids of the kept image tokens, how far the text after the image moves, and facts for the log.

    keep is a boolean vector over the grid_h * grid_w image tokens. The ids have shape [3, k], as (t, h, w)
    relative to s, in image order. The shift is relative to where the model itself starts that text."""
    if mode not in MODES:
        raise ValueError(f"positions must be one of {MODES}, got {mode!r}")
    keep = keep.detach().to("cpu", torch.bool).flatten()
    if keep.numel() != grid_h * grid_w or not bool(keep.any()):
        raise ValueError(f"keep must be a non-empty bool vector over the {grid_h}x{grid_w} image tokens")
    idx = torch.nonzero(keep).flatten()
    k = idx.numel()
    row, col = idx // grid_w, idx % grid_w
    side = max(grid_h, grid_w)
    info: dict[str, int] = {}
    zero = torch.zeros(k, dtype=torch.long)
    if mode == "renum_seq":
        j = torch.arange(k)
        rel, text_start = torch.stack([j, j, j]), k
    elif mode == "shift_only":
        rel, text_start = torch.stack([zero, row, col]), k
    else:
        rows, h, counts = torch.unique_consecutive(row, return_inverse=True, return_counts=True)
        first = counts.cumsum(0) - counts  # index of each row's first kept token
        w = torch.arange(k) - first[h]
        rel = torch.stack([zero, h, w])
        info = {"packed_rows": rows.numel(), "packed_cols": int(counts.max())}
        text_start = max(info["packed_rows"], info["packed_cols"])
    return rel, int(text_start - side), {**info, "text_offset": int(text_start - side)}


class Repositioner:
    """Context manager that renumbers positions while the model generates under a FastV policy.

    It acts through forward hooks. The text rotary embedding's hook notes the ids the model built for the call.
    A hook on each attention layer from `from_layer` on swaps in the rotation computed from the new ids."""

    def __init__(self, model, policy, span, mode: str, from_layer: int):
        """`policy` is the FastV policy of this item, whose kept set is read once it exists, and `span` says where
        the image tokens are and what grid they form."""
        if mode not in MODES:
            raise ValueError(f"positions must be one of {MODES}, got {mode!r}")
        self.policy, self.mode, self.from_layer = policy, mode, int(from_layer)
        self.vs, self.ve, self.grid_h, self.grid_w = span.start, span.end, span.grid_h, span.grid_w
        self.layers = {l: m for l, m in _text_attention_modules(model).items() if l >= self.from_layer}
        rotary = [m for m in model.modules() if type(m).__name__.endswith("TextRotaryEmbedding")]
        if len(rotary) != 1:
            raise ValueError(f"expected one text rotary embedding, found {len(rotary)}")
        self.rotary = rotary[0]
        self.info: dict[str, int] = {}
        self._handles = []
        self._ids = self._rotation = self._rel = None

    def __enter__(self) -> Self:
        self._handles = [self.rotary.register_forward_pre_hook(self._note_ids, with_kwargs=True)]
        self._handles += [m.register_forward_pre_hook(self._swap, with_kwargs=True) for m in self.layers.values()]
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _note_ids(self, module, args, kwargs):
        """Called once per forward, before the layers. Keeps the ids the model built."""
        self._ids = kwargs["position_ids"] if "position_ids" in kwargs else args[1]
        self._rotation = None

    def _swap(self, module, args, kwargs):
        """Give this layer the rotation of the new ids. It is computed once per forward."""
        if self._rotation is None:
            hidden = kwargs["hidden_states"]
            past = kwargs.get("past_key_values")
            start = 0 if past is None else int(past.get_seq_length(module.layer_idx))
            self._rotation = self.rotary.forward(hidden, self.new_ids(self._ids, start, hidden.shape[1]))
        return args, {**kwargs, "position_embeddings": self._rotation}

    def new_ids(self, ids: Tensor, start: int, n: int) -> Tensor:
        """The ids of the n tokens at positions start .. start+n-1 of the sequence, renumbered. A call that starts at 0
        holds the image and sets the layout. Later calls only move by the text shift."""
        ids = ids if ids.ndim == 3 else ids[None]
        ids = ids.expand(3, -1, -1).clone()
        if ids.shape[1] != 1 or ids.shape[2] != n:
            raise ValueError(f"expected position ids for one sequence of {n} tokens, got {tuple(ids.shape)}")
        if start == 0:
            kept = self._layout(ids)
        elif self._rel is None or start < self.ve:
            raise RuntimeError("renumbering: the whole prompt must be in the first forward call")
        token = torch.arange(start, start + n, device=ids.device)
        ids[:, 0, token >= self.ve] += self.info["text_offset"]
        if start == 0:
            s = ids[0, 0, self.vs].clone()
            ids[:, 0, self.vs + kept] = s + self._rel.to(ids.device, ids.dtype)
        return ids

    def _layout(self, ids: Tensor) -> Tensor:
        """Check that the model numbers this image as assumed, then work out the new layout. Returns the indices of
        the kept image tokens."""
        if ids.shape[2] <= self.ve:
            raise ValueError("renumbering needs the text after the image in the first call")
        dev = ids.device
        s = ids[0, 0, self.vs]
        i = torch.arange(self.grid_h * self.grid_w, device=dev)
        expected = torch.stack([torch.zeros_like(i), i // self.grid_w, i % self.grid_w]) + s
        if not (
            torch.equal(ids[:, 0, self.vs : self.ve], expected.to(ids.dtype))
            and bool((ids[:, 0, self.ve] == s + max(self.grid_h, self.grid_w)).all())
        ):
            raise ValueError(
                "this model does not number the image tokens as the renumbering assumes (t = s, "
                "h = s + row, w = s + column, text resuming at s + max(H, W))"
            )
        if self.policy.keep is None:
            raise RuntimeError("renumbering: FastV has not ranked the image tokens yet (from_layer must be >= k_layer)")
        self._rel, _, self.info = renumbered(self.policy.keep, self.grid_h, self.grid_w, self.mode)
        return torch.nonzero(self.policy.keep).flatten().to(dev)
