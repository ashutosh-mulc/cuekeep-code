"""Hide visual keys from chosen queries during free-running generation (gates G11–G13, decisions/0008).

`VisualKeyMasking` temporarily wraps the attention function that the text layers dispatch to
(`ALL_ATTENTION_FUNCTIONS["sdpa"]`, as in analysis/capture.py). Per call it lets *observers* read that
layer's queries and keys (rankings, triggers, per-step logs). It also lets one *policy* name visual keys
that some query rows must not see. The KV stays in memory: pruning here is masking. That matches
FastV's attention-mask variant and lets DSTP re-admit tokens. It does not save memory or time.

Exactness. A call in which the policy hides nothing goes straight to the model's own kernel, so an empty
policy reproduces the full model bit for bit (tested). Otherwise the call is computed as usual. The rows
whose causal window contains a hidden key are then recomputed through the same kernel with a boolean mask
(True = attend), and only those rows are replaced.

Positions are KV-sequence indices. A call with n queries and L keys (cache included) has its queries at
positions L−n … L−1. Decode step s (0-based) is the query at position P−1+s, where P is the prompt length.
That query predicts generated token s, so step 0 is the last prompt row of the prefill call (as in
analysis/capture.py). A generation of T tokens runs steps 0 … T−1.

Policies:
  FastV       Ranks the visual tokens once, in prefill, by the last prompt token's attention at layer K−1:
              softmax over all keys, mean over heads, image columns, top round(r·N_v) kept. From layer K on,
              every query sees only the kept tokens. This follows the official FastV code
              (pkunlp-icler/FastV, LlamaModel.forward, read 2026-11-26): 0-based layers, ranking from the
              previous layer's attention, last query row only.
  DSTP        FastV plus the decode-time trigger of Kim et al. (arXiv 2604.12358 v2, Sec. 4, Algorithm II).
              At each decode step whose window is closed, s = cos(a_anchor, a_step). Both vectors are
              softmaxes over the *retained* visual keys (Eq. 4–5), computed per head and then averaged
              over heads. The anchor is the last prompt token's query. If s < τ, take the top-k visual
              tokens of the step's attention over *all* visual keys (Eq. 1/6). Their union with the prefill
              set (k ≤ k* ≤ 2k, Eq. 7) is active for L steps, including this one, after which the prefill set
              is restored. Detection is skipped while the window is open, so a trigger neither resets nor
              extends it. The same set applies to every layer ≥ K (Appendix N).
              Choices the paper leaves open (recorded in decisions/0008): the signal is read at layer
              `signal_layer` (default K−1, FastV's ranking layer), and heads are averaged after the softmax.
  RegionMask  Hides a fixed set of visual tokens from every query at position ≥ P−1+t, in all layers.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from ..analysis.capture import _text_attention_modules

HiddenSpec = Tuple[int, Tensor, int]      # (first affected row position, hidden keys bool [L], first hidden key position)


def head_softmax(q: Tensor, k: Tensor, scale: float) -> Tensor:
    """Per-head attention of one query over a set of keys, in float32.

    q [H, d]; k [kvh, n, d] (GQA: head h uses kv head h // (H / kvh), as in HF `repeat_kv`) → [H, n].
    """
    H, d = q.shape
    kvh, n, _ = k.shape
    grp = H // kvh
    logits = scale * torch.einsum("gid,gnd->gin", q.float().reshape(kvh, grp, d), k.float())
    return torch.softmax(logits.reshape(H, n), dim=-1)


def _scale(module, query: Tensor) -> float:
    return float(getattr(module, "scaling", query.shape[-1] ** -0.5))


class MaskPolicy:
    """Base class: hides nothing. Subclasses override `observe`, `hidden` and `visible_fraction`."""
    name = "full"
    count_layer = 0                     # the layer at which each decode step's visible fraction is recorded

    def __init__(self, visual: Tuple[int, int], prompt_len: int):
        self.vs, self.ve = int(visual[0]), int(visual[1])
        self.P = int(prompt_len)
        self.n_vis = self.ve - self.vs
        if self.n_vis <= 0 or self.ve > self.P:
            raise ValueError(f"visual span {visual} must be non-empty and inside the prompt (P={prompt_len})")
        self.visible: List[float] = []   # per decode step, fraction of visual tokens visible where the policy masks
        self._buf: Optional[Tensor] = None

    def observe(self, layer: int, module, query: Tensor, key: Tensor, pos0: int) -> None:
        pass

    def hidden(self, layer: int, pos0: int, n: int, L: int, device) -> Optional[HiddenSpec]:
        return None

    def visible_fraction(self, step: int) -> float:
        return 1.0

    def summary(self) -> Dict[str, object]:
        v = self.visible
        return {"visible_visual_frac": (sum(v) / len(v)) if v else 1.0, "steps_recorded": len(v)}

    def _hidden_vector(self, L: int, device, visual_hidden: Tensor) -> Tensor:
        """A bool [L] view: True at the hidden visual positions. Reuses one buffer, grown by doubling."""
        if self._buf is None or self._buf.numel() < L or self._buf.device != torch.device(device):
            size = max(L, 2 * (self._buf.numel() if self._buf is not None else self.P))
            self._buf = torch.zeros(size, dtype=torch.bool, device=device)
        self._buf[self.vs:self.ve] = visual_hidden
        return self._buf[:L]


class FastV(MaskPolicy):
    name = "fastv"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, keep_ratio: float, k_layer: int = 2):
        super().__init__(visual, prompt_len)
        if not 0.0 < float(keep_ratio) <= 1.0:
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
        if int(k_layer) < 1:
            raise ValueError("FastV ranks with the attention of layer K-1, so k_layer must be >= 1")
        self.keep_ratio, self.k_layer = float(keep_ratio), int(k_layer)
        self.keep_n = min(self.n_vis, max(1, round(self.keep_ratio * self.n_vis)))
        self.count_layer = self.k_layer
        self.keep: Optional[Tensor] = None           # bool [n_vis], set during prefill
        self._first_hidden: Optional[int] = None

    def _rank(self, module, query: Tensor, key: Tensor) -> None:
        a = head_softmax(query[0, :, self.P - 1], key[0, :, :self.P], _scale(module, query))   # [H, P]
        score = a.mean(0)[self.vs:self.ve]
        keep = torch.zeros(self.n_vis, dtype=torch.bool, device=score.device)
        keep[torch.topk(score, self.keep_n).indices] = True
        self.keep = keep
        self._set_active(keep)

    def _set_active(self, active: Tensor) -> None:
        self._active = active
        dropped = torch.nonzero(~active)
        self._first_hidden = self.vs + int(dropped[0]) if dropped.numel() else None   # one sync per change

    def observe(self, layer, module, query, key, pos0):
        if layer == self.k_layer - 1 and pos0 == 0 and query.shape[2] >= self.P:      # prefill (or teacher forcing)
            self._rank(module, query, key)

    def active(self) -> Tensor:
        if self.keep is None:
            raise RuntimeError("FastV: no ranking yet; the prefill call must run first")
        return self._active

    def hidden(self, layer, pos0, n, L, device):
        if layer < self.k_layer:
            return None
        act = self.active()
        if self._first_hidden is None:
            return None
        return 0, self._hidden_vector(L, device, ~act), self._first_hidden

    def visible_fraction(self, step: int) -> float:
        return float(self.active().sum()) / self.n_vis


class DSTP(FastV):
    name = "dstp"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, keep_ratio: float, k_layer: int = 2,
                 tau: float = 0.75, window: int = 20, signal_layer: Optional[int] = None):
        super().__init__(visual, prompt_len, keep_ratio, k_layer)
        if int(window) < 1:
            raise ValueError("window (L) must be >= 1")
        self.tau, self.window = float(tau), int(window)
        self.signal_layer = self.k_layer - 1 if signal_layer is None else int(signal_layer)
        self.remain = 0
        self._q_anchor: Optional[Tensor] = None
        self._anchor: Optional[Tensor] = None
        self.scores: List[Tuple[int, float]] = []    # (step, s) at every step where detection ran
        self.triggers: List[int] = []                # steps at which a window opened
        self.readmitted: List[int] = []              # tokens added by each trigger (k* − k)

    def observe(self, layer, module, query, key, pos0):
        super().observe(layer, module, query, key, pos0)
        if layer != self.signal_layer:
            return
        n = query.shape[2]
        if pos0 == 0 and n >= self.P:
            if n != self.P:
                raise ValueError("DSTP runs step by step; teacher-forced passes are not supported")
            self._q_anchor = query[0, :, self.P - 1].detach().clone()
            return
        if n != 1:
            raise ValueError(f"DSTP expects one query per decode call, got {n}")
        keep = self.keep
        if keep is None:
            raise RuntimeError("DSTP: no prefill ranking (signal_layer must not come before the prefill call)")
        scale = _scale(module, query)
        kv = key[0, :, self.vs:self.ve]
        step = pos0 - (self.P - 1)
        if self._anchor is None:
            self._anchor = head_softmax(self._q_anchor, kv[:, keep], scale).mean(0)             # Eq. 4, t0
        if self.remain == 0:
            a = head_softmax(query[0, :, 0], kv[:, keep], scale).mean(0)                        # Eq. 4
            s = float(F.cosine_similarity(a, self._anchor, dim=0))                              # Eq. 5
            self.scores.append((step, s))
            if s < self.tau:
                full = head_softmax(query[0, :, 0], kv, scale).mean(0)                          # Eq. 1 / 6
                new = torch.zeros_like(keep)
                new[torch.topk(full, self.keep_n).indices] = True
                self._set_active(keep | new)                                                    # Eq. 7
                self.remain = self.window
                self.triggers.append(step)
                self.readmitted.append(int((new & ~keep).sum()))
        else:
            self.remain -= 1
            if self.remain == 0:
                self._set_active(keep)                                                          # revert

    def summary(self):
        out = super().summary()
        ss = [s for _, s in self.scores]
        out.update(dstp_triggers=len(self.triggers), dstp_trigger_steps=self.triggers[:200],
                   dstp_readmitted_mean=(sum(self.readmitted) / len(self.readmitted)) if self.readmitted else 0.0,
                   dstp_score_min=min(ss) if ss else None, dstp_score_mean=(sum(ss) / len(ss)) if ss else None)
        return out


class RegionMask(MaskPolicy):
    name = "region_mask"
    count_layer = 0

    def __init__(self, visual: Tuple[int, int], prompt_len: int, positions: Iterable[int], from_step: int):
        super().__init__(visual, prompt_len)
        pos = sorted({int(p) for p in positions})
        if not pos:
            raise ValueError("RegionMask needs at least one token position")
        if pos[0] < self.vs or pos[-1] >= self.ve:
            raise ValueError(f"region positions must lie in the visual span [{self.vs}, {self.ve})")
        if int(from_step) < 0:
            raise ValueError("from_step must be >= 0")
        self.positions = pos
        self.from_step = int(from_step)
        self.row_from = self.P - 1 + self.from_step
        self._vis_hidden: Optional[Tensor] = None

    def hidden(self, layer, pos0, n, L, device):
        if pos0 + n - 1 < self.row_from:
            return None
        if self._vis_hidden is None or self._vis_hidden.device != torch.device(device):
            h = torch.zeros(self.n_vis, dtype=torch.bool, device=device)
            h[torch.tensor(self.positions, device=device) - self.vs] = True
            self._vis_hidden = h
        return self.row_from, self._hidden_vector(L, device, self._vis_hidden), self.positions[0]

    def visible_fraction(self, step: int) -> float:
        return 1.0 - len(self.positions) / self.n_vis if step >= self.from_step else 1.0


class StepProbe:
    """Per-decode-step signals at chosen layers, for later analysis (G13, G14). Read-only.

    rvis_cos  cosine between the step's attention over the visual tokens (softmax over visual keys, mean
              over heads; DSTP Eq. 1) and the same vector for step 0 (the last prompt token). This is DSTP's
              RVIS score (Sec. 3.1), unpruned.
    key_mass  the step's attention mass on `key_positions`, from *unmasked* logits (softmax over all keys
              up to the query, mean over heads). Under a region mask this is the attention the step would
              give the hidden region, not what it actually receives (zero). In G14 the positions are the
              whole image, so this is the step's attention mass on the image.
    """

    def __init__(self, visual: Tuple[int, int], prompt_len: int, layers: Sequence[int],
                 key_positions: Optional[Sequence[int]] = None):
        self.vs, self.ve, self.P = int(visual[0]), int(visual[1]), int(prompt_len)
        self.layers = sorted({int(l) for l in layers})
        self.key = sorted({int(p) for p in key_positions}) if key_positions else []
        self._anchor: Dict[int, Tensor] = {}
        self._cos: Dict[int, List[Tensor]] = {l: [] for l in self.layers}
        self._mass: Dict[int, List[Tensor]] = {l: [] for l in self.layers}
        self._key_idx: Optional[Tensor] = None

    def observe(self, layer, module, query, key, pos0):
        if layer not in self._cos:
            return
        n = query.shape[2]
        scale = _scale(module, query)
        if self._key_idx is None and self.key:
            self._key_idx = torch.tensor(self.key, device=key.device)
        for p in range(max(pos0, self.P - 1), pos0 + n):
            q = query[0, :, p - pos0]
            vis = head_softmax(q, key[0, :, self.vs:self.ve], scale).mean(0)
            if p == self.P - 1:
                self._anchor[layer] = vis
            self._cos[layer].append(F.cosine_similarity(vis, self._anchor[layer], dim=0))
            if self._key_idx is not None:
                full = head_softmax(q, key[0, :, :p + 1], scale).mean(0)
                self._mass[layer].append(full[self._key_idx].sum())

    def result(self) -> Dict[str, Dict[str, List[float]]]:
        def to_list(xs: List[Tensor]) -> List[float]:
            return [round(float(v), 5) for v in torch.stack(xs).cpu()] if xs else []
        return {"rvis_cos": {str(l): to_list(v) for l, v in self._cos.items()},
                "key_mass": {str(l): to_list(v) for l, v in self._mass.items()} if self.key else {}}


class VisualKeyMasking:
    """Context manager that applies a `MaskPolicy` (and read-only observers) inside a Qwen3-VL forward."""

    def __init__(self, model, policy: Optional[MaskPolicy] = None, observers: Sequence = (), chunk: int = 256):
        mods = _text_attention_modules(model)
        self.layer_of = {id(m): l for l, m in mods.items()}
        self.n_layers = len(mods)
        self.impl = next(iter(mods.values())).config._attn_implementation or "sdpa"
        self.policy = policy
        self.observers = list(observers)
        self.chunk = int(chunk)
        self.masked_calls = 0
        self._registry = None

    def __enter__(self) -> "VisualKeyMasking":
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        if self.impl == "eager" or self.impl not in ALL_ATTENTION_FUNCTIONS:
            raise ValueError(f"VisualKeyMasking needs a registered attention kernel such as 'sdpa', got {self.impl!r}")
        self._registry = ALL_ATTENTION_FUNCTIONS
        self._had_local = self.impl in ALL_ATTENTION_FUNCTIONS._local_mapping
        self._prev = ALL_ATTENTION_FUNCTIONS._local_mapping.get(self.impl)
        base = ALL_ATTENTION_FUNCTIONS[self.impl]

        def wrapped(module, query, key, value, attention_mask, **kwargs):
            return self._forward(base, module, query, key, value, attention_mask, **kwargs)

        ALL_ATTENTION_FUNCTIONS[self.impl] = wrapped
        return self

    def __exit__(self, *exc) -> None:
        if self._had_local:
            self._registry[self.impl] = self._prev
        else:
            del self._registry[self.impl]

    @torch.no_grad()
    def _forward(self, base, module, query, key, value, attention_mask, **kwargs):
        layer = self.layer_of.get(id(module))
        if layer is None:                                              # vision tower
            return base(module, query, key, value, attention_mask, **kwargs)
        if query.shape[0] != 1:
            raise ValueError("VisualKeyMasking supports batch size 1")
        n, L = query.shape[2], key.shape[2]
        pos0 = L - n
        for ob in self.observers:
            ob.observe(layer, module, query, key, pos0)
        pol = self.policy
        if pol is None:
            return base(module, query, key, value, attention_mask, **kwargs)
        pol.observe(layer, module, query, key, pos0)
        if layer == pol.count_layer:
            for p in range(max(pos0, pol.P - 1), pos0 + n):
                pol.visible.append(pol.visible_fraction(p - (pol.P - 1)))
        spec = pol.hidden(layer, pos0, n, L, key.device)
        if spec is None:
            return base(module, query, key, value, attention_mask, **kwargs)
        row_from, hidden, first_hidden = spec
        a0 = max(0, max(int(row_from), int(first_hidden)) - pos0)      # rows that can see a hidden key
        if a0 >= n:
            return base(module, query, key, value, attention_mask, **kwargs)
        out, weights = (base(module, query, key, value, attention_mask, **kwargs) if a0 > 0 else (None, None))
        kpos = torch.arange(L, device=key.device)
        parts = []
        for a in range(a0, n, self.chunk):
            b = min(n, a + self.chunk)
            qpos = pos0 + torch.arange(a, b, device=key.device)
            allowed = (kpos[None, :] <= qpos[:, None]) & ~hidden[None, :]
            if attention_mask is not None:
                am = attention_mask
                if am.shape[-1] != L:
                    raise ValueError(f"attention mask covers {am.shape[-1]} keys, expected {L}")
                am = am[0, 0, a:b] if am.shape[-2] == n else am[0, 0]
                allowed = allowed & (am if am.dtype == torch.bool else am == 0)
            sub, _ = base(module, query[:, :, a:b], key, value, allowed[None, None], **kwargs)
            parts.append(sub)
        self.masked_calls += 1
        rows = torch.cat(parts, dim=1)
        if out is None:
            return rows, weights
        out[:, a0:] = rows
        return out, weights
