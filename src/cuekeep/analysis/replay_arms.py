"""The arms of E032: what the reasoning written after the opening inherits, as masks of the project's own hook.

The model writes its own trace with the whole image (greedy). The trace is then replayed in one teacher forced pass per
arm (teacher_forced.final_hidden), so every arm reads the same text and differs only by its mask. Decode step s is query
row P-1+s, where P is the prompt length, as in masking.py.

Every query row gets a class: the WHOLE image, a THIRD (FastV's kept set, ranked at layer k-1 from the last prompt token
and hidden from layer k on), or NOTHING (the image hidden in every layer). E is the opening, in decode steps.

  arm      prompt rows   steps 0 to E-1   steps E to 2E-1   steps from 2E on
  pp       third         third            third             third
  wp       whole         third            third             third
  po       third         whole            third             third
  ww       whole         whole            third             third
  late     whole         third            whole             third
  rand0/1  whole         whole            random third      random third
  none     whole         whole            nothing           nothing
  null     hides nothing, through the masked kernel (the round-off floor)

Amendment 1 adds three arms. In po the opening reads the whole image, but the dropped image tokens were computed under the
prompt's mask, which hides each of them even from itself. FastV never reads them again, so there it does not matter. In po
it does. The new arms compute the dropped tokens with the whole image and prune only the rows that FastV keeps:

  arm      kept image tokens   question words   steps 0 to E-1   steps from E on
  pc       third               third            whole            third             po without the damaged tokens
  pk       third               whole            whole            third             only the image tokens lose their context
  pq       whole               third            whole            third             only the question's words are pruned

The random arms keep a random third, fixed by the problem's order and the arm number (the same numbers as the Kaggle copy
in experiments/E032-prompt-or-opening-replay/replay.py, which tests/test_e032_server.py checks against).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..conditions.masking import FastV, NullMask, RegionMask

WHOLE, THIRD, NOTHING, IF_KEPT = 0, 1, 2, 3      # IF_KEPT: an image row that is a THIRD row only if its own token is kept
ARMS = ("null", "pp", "wp", "po", "ww", "late", "rand0", "rand1", "none")            # registered
SPLIT_ARMS = ("pc", "pk", "pq")                                                         # amendment 1


def row_classes(arm: str, prompt_len: int, n_rows: int, opening: int,
                visual: Optional[Tuple[int, int]] = None) -> torch.Tensor:
    """The class of every query row, as a long tensor of length n_rows. The split arms need the image's [start, end)."""
    s = torch.arange(n_rows) - (int(prompt_len) - 1)          # decode step of each row; negative in the prompt
    E = int(opening)
    c = torch.zeros(n_rows, dtype=torch.long)
    if arm == "pp":
        c[:] = THIRD
    elif arm == "wp":
        c[s >= 0] = THIRD
    elif arm == "po":
        c[(s < 0) | (s >= E)] = THIRD
    elif arm in ("ww", "rand0", "rand1"):
        c[s >= E] = THIRD
    elif arm == "late":
        c[((s >= 0) & (s < E)) | (s >= 2 * E)] = THIRD
    elif arm == "none":
        c[s >= E] = NOTHING
    elif arm in SPLIT_ARMS:
        if visual is None:
            raise ValueError(f"arm {arm} needs the image's position in the prompt")
        c[s >= E] = THIRD
        if arm in ("pc", "pk"):
            c[visual[0]:visual[1]] = IF_KEPT
        if arm in ("pc", "pq"):
            c[visual[1]:int(prompt_len) - 1] = THIRD       # the question's words, up to the row before step 0
    elif arm != "null":
        raise ValueError(f"unknown arm {arm!r}; use one of {ARMS + SPLIT_ARMS}")
    return c


class ArmPolicy(FastV):
    """One arm as a masking policy. It ranks FastV's kept set like FastV does, or keeps a random third for the random arms,
    and hides the rows that its class table gives."""

    name = "arm"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, arm: str, n_rows: int, opening: int,
                 keep_ratio: float = 0.333, k_layer: int = 2, seed: int = 0):
        super().__init__(visual, prompt_len, keep_ratio, k_layer)
        if arm in ("null", "none"):
            raise ValueError(f"{arm} is a NullMask or RegionMask, not an ArmPolicy")
        self.arm = arm
        self.cls = row_classes(arm, prompt_len, int(n_rows), opening, (self.vs, self.ve))
        self.random = arm.startswith("rand")
        if self.random:
            g = torch.Generator().manual_seed(1000 * int(seed) + int(arm[4:]))
            keep = torch.zeros(self.n_vis, dtype=torch.bool)
            keep[torch.randperm(self.n_vis, generator=g)[: self.keep_n]] = True
            self.keep = keep
            self._set_active(keep)

    def observe(self, layer, module, query, key, pos0):
        """FastV ranks the image at layer k-1 during the prefill. The random arms have no ranking."""
        if not self.random:
            super().observe(layer, module, query, key, pos0)

    def hidden(self, layer, pos0, n, L, device):
        """The rows to hide in this layer, as one row per query row (the per-row form of masking.py)."""
        c = self.cls.to(device)
        nothing = c == NOTHING
        third = (c == THIRD) & (layer >= self.k_layer)
        if not bool(nothing.any()) and not bool(third.any()):
            return None                                    # every arm here has THIRD rows from layer k on
        hid = torch.zeros(c.shape[0], self.n_vis, dtype=torch.bool, device=device)
        if bool(third.any()):
            if self.keep is None:
                raise RuntimeError("ArmPolicy: the kept set is not ranked yet; the prefill must run first")
            keep = self.keep.to(device)
            third[self.vs:self.ve] |= (c[self.vs:self.ve] == IF_KEPT) & keep
            hid[third] = ~keep
        hid[nothing] = True
        return 0, hid, self.vs

    def visible_fraction(self, step: int) -> float:
        """The share of image tokens that decode step `step` sees (logged, not used for masking)."""
        q = step + self.P - 1
        c = int(self.cls[q]) if 0 <= q < self.cls.shape[0] else THIRD
        if c == NOTHING:
            return 0.0
        if c == THIRD and self.keep is not None:
            return float(self.keep.sum()) / self.n_vis
        return 1.0


def make_policy(arm: str, visual: Tuple[int, int], prompt_len: int, n_rows: int, opening: int,
                keep_ratio: float, k_layer: int, seed: int):
    """The masking policy of one arm (None is never returned: the unmasked pass is run by the caller)."""
    if arm == "null":
        return NullMask(visual, prompt_len, 0)
    if arm == "none":
        return RegionMask(visual, prompt_len, range(visual[0], visual[1]), int(opening))
    return ArmPolicy(visual, prompt_len, arm, n_rows, opening, keep_ratio, k_layer, seed)


def measure(kl: np.ndarray, end: int, E: int, bin_: int) -> Dict[str, Any]:
    """Mean KL over the thinking steps from E on and from 2E on, the thinking segments, and bins of `bin_` steps."""
    def mean(a: int, b: int) -> Optional[float]:
        return float(kl[a:min(b, end)].mean()) if a < end else None
    edges = [(0, 64), (64, E), (E, 2 * E), (2 * E, 4 * E), (4 * E, 10 ** 9)]
    return {"from_E": mean(E, end), "from_2E": mean(2 * E, end),
            "seg": {f"{a}-{b if b < 10 ** 9 else 'end'}": mean(a, b) for a, b in edges},
            "bins": [float(f"{kl[a:min(a + bin_, end)].mean():.4g}") for a in range(0, end, bin_)]}


def replay_trace(adapter, inputs: Dict[str, Any], ids: List[int], close_id: Optional[int], opening: int,
                 keep_ratio: float, k_layer: int, bin_: int, seed: int) -> Dict[str, Any]:
    """Every arm on one trace. Returns the row to store: the lengths, the agreement of the unmasked replay with the trace,
    and each arm's measures. Raises if an arm gives a value that is not finite."""
    from ..analysis.teacher_forced import argmax_agreement, compare, final_hidden, think_end_of, tf_kwargs

    model = adapter.model
    head = model.lm_head
    (span,) = adapter.visual_spans(inputs)
    visual = (span.start, span.end)
    P, T = int(inputs["input_ids"].shape[1]), len(ids)
    n_rows = P + T - 1
    E = int(opening)
    kw = tf_kwargs(inputs, ids)
    h_ref = final_hidden(model, kw, P, T)
    if not bool(torch.isfinite(h_ref).all()):
        raise RuntimeError("the unmasked replay has values that are not finite")
    end = think_end_of(ids, close_id)
    end = T if end is None else end
    row: Dict[str, Any] = {"T": T, "P": P, "n_vis": span.num_tokens, "think_end": end, "closed": end < T,
                           "agree": round(argmax_agreement(head, h_ref, ids), 5), "arms": {}}
    for arm in ARMS + SPLIT_ARMS:
        pol = make_policy(arm, visual, P, n_rows, E, keep_ratio, k_layer, seed)
        h = final_hidden(model, kw, P, T, pol)
        kl, _ = compare(head, h_ref, h, ids)
        kl = kl.numpy()
        if not np.isfinite(kl).all():
            raise RuntimeError(f"arm {arm}: the KL is not finite")
        row["arms"][arm] = measure(kl, end, E, bin_)
    return row
