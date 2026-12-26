"""Hide image tokens from chosen steps while the model generates.

Nothing is removed from memory. "Pruning" here means attention masking: a hidden token keeps its cached
key and value, but the chosen rows cannot attend to it. This matches the mask variant of FastV and lets
DSTP bring tokens back later. It saves no memory and no time.

How it works
    VisualKeyMasking wraps the attention function of the text layers while generate() runs. In each layer
    it lets "observers" read the queries and keys (rankings, DSTP's trigger, per step logs) and lets one
    "policy" say which image tokens which rows must not see. A call in which nothing is hidden goes straight
    to the model's own kernel, so an empty policy gives exactly the full model. Otherwise only the rows that
    could see a hidden token are computed again with a boolean mask (True means attend).

Positions and steps
    P is the prompt length. Decode step s (starting at 0) is the query at position P-1+s, and it predicts
    generated token s. So step 0 is the last prompt token, computed in the prefill call.

Policies
    FastV       Ranks the image tokens once, during the prefill, by the attention of the last prompt token at
                layer K-1 (softmax over all keys, averaged over heads). It keeps the best round(r * N_v) of
                the N_v image tokens and hides the rest from layer K on. This follows the official code
                (pkunlp-icler/FastV, LlamaModel.forward, read 2026-11-26), with 0 based layers.
    DSTP        FastV plus the trigger of Kim et al. (arXiv 2604.12358 v2, Section 4, Algorithm II).
                While no window is open, each step computes s = cos(a_anchor, a_step). Both vectors are
                softmaxes over the kept image tokens only (equations 4 and 5), computed per head and then
                averaged. The anchor is the last prompt token. When s < tau, every image token is scored
                again (equation 6, see reselect_scores) and the best k are added to the kept set (equation 7).
                The larger set is used for the next L steps, l+1 to l+L, because Figure 6(b) passes the set
                chosen at step l to step l+1. Then the kept set is restored. Detection pauses while the window
                is open. The same set applies to every layer from K on (Appendix N).
                Two options exist only to reproduce older runs: reselect="joint" (one softmax over all image
                tokens, used before 2026-12-22) and apply_from="same" (the window starts at step l, used
                before 2026-12-23).
                The paper leaves two choices open (decisions/0008). The signal is read at layer signal_layer
                (default K-1, the FastV ranking layer), and heads are averaged after the softmax.
    RegionMask  Hides a fixed set of image tokens from every step at or after t, in all layers or only in the
                given ones.
    VisionPulse Xu et al. (ICML 2026, arXiv 2605.31457). The prompt sees the whole image. At every decode step
                the image tokens are scored again with the current token's attention at the anchor layer (softmax
                over all keys, averaged over heads, equation 2). A temperature scaled softmax of the same logits
                gives the share of attention on the image, taken as the maximum over heads (equations 5 to 7).
                That share times N_v, clamped to the paper's range, is the number of tokens kept. From the anchor
                layer on the step attends to those tokens only. decisions/0019 lists what the paper leaves open.
    ImageOff    Hides the whole image from the given layer on, from a given decode step (E030).
    KeepSet     FastV's masking with a kept set chosen before the prefill: a random set, or DivPrune's most
                diverse set of projector outputs (E016 to E020).
    NullMask    Hides nothing but still sends the rows through the boolean mask path. It measures the rounding
                noise of a masked pass (E015).
    TeacherForcedDSTP
                Replays DSTP's schedule on a fixed trace in a single pass (E015). The signal layer lies below
                the first masked layer, so the whole schedule can be computed from that layer and then applied
                row by row. Variants keep only the early or the late windows, or place the same number of
                windows at random steps.
    FastVCutoff FastV, and from step t on the whole image hidden from every step in every layer (E022).
    RegionWindow
                RegionMask for the steps from t up to t+w only. The region is visible again afterwards (E015).
    QuestionBlock
                The prompt text after the image (the question and the chat template) cannot see the image, so
                it cannot carry what it read into the reasoning. The image can also be hidden from step t on.

A policy normally hides the same tokens from every row of a call. When the rows of one call differ (a teacher
forced pass, or a prefill that crosses the change), it returns one mask per row. Tests check that both forms
give the same result."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from ..analysis.capture import _text_attention_modules

# What a policy asks to hide in one attention call: (first affected row position, hidden tokens, first
# position of a hidden token). The hidden tokens are a boolean vector over all keys, or a
# [rows, image tokens] matrix with one row per query row.
HiddenSpec = Tuple[int, Tensor, int]


def head_logits(q: Tensor, k: Tensor, scale: float) -> Tensor:
    """The attention logits of one query over a set of keys, one row per head, in float32.

    q has shape [H, d] for H heads. k has shape [kvh, n, d], where several heads share one key/value head as in
    Hugging Face's repeat_kv. The result has shape [H, n]."""
    H, d = q.shape
    kvh, n, _ = k.shape
    grp = H // kvh
    logits = scale * torch.einsum("gid,gnd->gin", q.float().reshape(kvh, grp, d), k.float())
    return logits.reshape(H, n)


def head_softmax(q: Tensor, k: Tensor, scale: float) -> Tensor:
    """The attention of one query over a set of keys, one softmax per head, in float32. The shapes are those of
    head_logits."""
    return torch.softmax(head_logits(q, k, scale), dim=-1)


def multi_head_softmax(q: Tensor, k: Tensor, scale: float) -> Tensor:
    """head_softmax for m queries at once. q has shape [H, m, d], k has shape [kvh, n, d], and the result has
    shape [H, m, n] in float32."""
    H, m, d = q.shape
    kvh, n, _ = k.shape
    grp = H // kvh
    logits = scale * torch.einsum("gimd,gnd->gimn", q.float().reshape(kvh, grp, m, d), k.float())
    return torch.softmax(logits.reshape(H, m, n), dim=-1)


RESELECT = ("per_set", "joint")           # how DSTP scores the visual tokens when its trigger fires
APPLY_FROM = ("next", "same")             # DSTP: first step that sees the re-selected set, l+1 (Fig. 6b) or l itself


def reselect_scores(q: Tensor, k: Tensor, keep: Tensor, scale: float, reselect: str = "per_set") -> Tensor:
    """DSTP's score for every image token at a step where the trigger fires, averaged over heads.

    q is the step's query [H, d]. k holds the keys of all image tokens [kvh, n_vis, d] in image order. keep is
    the boolean vector of the tokens kept at the prefill. The result has one score per image token.

    reselect="per_set" is the paper's equation 6 (arXiv 2604.12358 v2). The kept and the dropped tokens each
    get their own softmax (Algorithm II, lines 13 and 17) and the two results are put back in image order.
    This is the default.

    reselect="joint" uses one softmax over all image tokens. This repo did that before 2026-12-22 (E010, E011,
    E015), and the option stays so those runs can be reproduced."""
    if reselect == "joint":
        return head_softmax(q, k, scale).mean(0)
    if reselect != "per_set":
        raise ValueError(f"reselect must be one of {RESELECT}, got {reselect!r}")
    out = torch.zeros(keep.numel(), dtype=torch.float32, device=k.device)
    for part in (keep, ~keep):
        if bool(part.any()):
            out[part] = head_softmax(q, k[:, part], scale).mean(0)
    return out


def _scale(module, query: Tensor) -> float:
    """The attention scaling factor of a layer, usually 1 / sqrt(head dimension)."""
    return float(getattr(module, "scaling", query.shape[-1] ** -0.5))


class MaskPolicy:
    """Base class: hides nothing. Subclasses override `observe`, `hidden` and `visible_fraction`."""
    name = "full"
    count_layer = 0                     # the layer at which each decode step's visible fraction is recorded

    def __init__(self, visual: Tuple[int, int], prompt_len: int):
        """`visual` is the image's [start, end) positions in the prompt and `prompt_len` is the length of the
        prompt."""
        self.vs, self.ve = int(visual[0]), int(visual[1])
        self.P = int(prompt_len)
        self.n_vis = self.ve - self.vs
        if self.n_vis <= 0 or self.ve > self.P:
            raise ValueError(f"visual span {visual} must be non-empty and inside the prompt (P={prompt_len})")
        self.visible: List[float] = []   # per decode step, fraction of visual tokens visible where the policy masks
        self._buf: Optional[Tensor] = None

    def observe(self, layer: int, module, query: Tensor, key: Tensor, pos0: int) -> None:
        """Called for every attention layer with its queries and keys. pos0 is the position of the first query."""
        pass

    def hidden(self, layer: int, pos0: int, n: int, L: int, device) -> Optional[HiddenSpec]:
        """What this layer call must hide, as a HiddenSpec, or None to run the model's own attention unchanged."""
        return None

    def visible_fraction(self, step: int) -> float:
        """The share of image tokens that decode step `step` can see in the masked layers. Used for logging."""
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
    """Keep the image tokens the last prompt token attends to most, and hide the others from layer k_layer on.
    With from_step=N the prompt and the first N steps still see the whole image."""
    name = "fastv"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, keep_ratio: float, k_layer: int = 2,
                 from_step: Optional[int] = None, rank_layer: Optional[int] = None):
        """`keep_ratio` is the share of image tokens that FastV keeps and `k_layer` the first layer it prunes.
        `from_step` delays pruning, so that the prompt and the first `from_step` decode steps see the whole
        image. `rank_layer` is the layer whose attention ranks the tokens. It is K-1 by default, as in the official
        code. VisionPulse ranks and prunes at the same layer, so its comparisons set rank_layer to K (E029)."""
        super().__init__(visual, prompt_len)
        if from_step is not None and int(from_step) < 0:
            raise ValueError("from_step must be >= 0")
        # None: FastV as published (every query from layer K on, the prompt included). A step N: the prompt and
        # decode steps < N see the whole image, and FastV's set applies from step N on (E015's schedule baseline).
        self.row_from = 0 if from_step is None else self.P - 1 + int(from_step)
        if not 0.0 < float(keep_ratio) <= 1.0:
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
        if int(k_layer) < 1:
            raise ValueError("FastV ranks with the attention of layer K-1, so k_layer must be >= 1")
        self.keep_ratio, self.k_layer = float(keep_ratio), int(k_layer)
        self.rank_layer = self.k_layer - 1 if rank_layer is None else int(rank_layer)
        if not 0 <= self.rank_layer <= self.k_layer:
            raise ValueError("rank_layer must lie in [0, k_layer], so that the set exists when layer K is masked")
        self.keep_n = min(self.n_vis, max(1, round(self.keep_ratio * self.n_vis)))
        self.count_layer = self.k_layer
        self.keep: Optional[Tensor] = None           # bool [n_vis], set during prefill
        self._first_hidden: Optional[int] = None

    def _rank(self, module, query: Tensor, key: Tensor) -> None:
        """Choose the kept set from the last prompt token's attention in this layer."""
        a = head_softmax(query[0, :, self.P - 1], key[0, :, :self.P], _scale(module, query))   # [H, P]
        score = a.mean(0)[self.vs:self.ve]
        keep = torch.zeros(self.n_vis, dtype=torch.bool, device=score.device)
        keep[torch.topk(score, self.keep_n).indices] = True
        self.keep = keep
        self._set_active(keep)

    def _set_active(self, active: Tensor) -> None:
        """Make `active` (a boolean vector over the image tokens) the set visible from now on."""
        self._active = active
        dropped = torch.nonzero(~active)
        self._first_hidden = self.vs + int(dropped[0]) if dropped.numel() else None   # one sync per change

    def observe(self, layer, module, query, key, pos0):
        if layer == self.rank_layer and pos0 == 0 and query.shape[2] >= self.P:        # prefill (or teacher forcing)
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
        return self.row_from, self._hidden_vector(L, device, ~act), self._first_hidden

    def visible_fraction(self, step: int) -> float:
        if step < self.row_from - (self.P - 1):
            return 1.0
        return float(self.active().sum()) / self.n_vis


class DSTP(FastV):
    """FastV that adds tokens back for a while when the attention over the kept tokens drifts from the prompt's.
    See the module docstring for the rule."""
    name = "dstp"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, keep_ratio: float, k_layer: int = 2,
                 tau: float = 0.75, window: int = 20, signal_layer: Optional[int] = None,
                 reselect: str = "per_set", apply_from: str = "next"):
        """`tau` is the score below which DSTP brings tokens back and `window` (L) is the number of steps they stay.
        `reselect` chooses how those tokens are ranked and `apply_from` from which step they count."""
        super().__init__(visual, prompt_len, keep_ratio, k_layer)
        if int(window) < 1:
            raise ValueError("window (L) must be >= 1")
        if reselect not in RESELECT:
            raise ValueError(f"reselect must be one of {RESELECT}, got {reselect!r}")
        if apply_from not in APPLY_FROM:
            raise ValueError(f"apply_from must be one of {APPLY_FROM}, got {apply_from!r}")
        self.tau, self.window, self.reselect, self.apply_from = float(tau), int(window), reselect, apply_from
        self._pending: Optional[Tensor] = None       # "next": the set the following step switches to
        self.signal_layer = self.k_layer - 1 if signal_layer is None else int(signal_layer)
        if self.signal_layer >= self.k_layer:
            raise ValueError("the signal layer must be below K: a masked signal would depend on DSTP's own set")
        self.remain = 0
        self._q_anchor: Optional[Tensor] = None
        self._anchor: Optional[Tensor] = None
        self.scores: List[Tuple[int, float]] = []    # (step, s) at every step where detection ran
        self.triggers: List[int] = []                # steps at which a window opened
        self.readmitted: List[int] = []              # how many tokens each trigger added

    def observe(self, layer, module, query, key, pos0):
        """Run DSTP on one attention call. The prefill stores the query of the last prompt position as the anchor.
        Each decode step outside a window compares its attention over the kept tokens with the anchor's. When the
        two differ too much, a second set of tokens is added for L steps and then removed."""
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
        if self._pending is not None:
            self._set_active(self._pending)
            self._pending = None
        if self._anchor is None:
            self._anchor = head_softmax(self._q_anchor, kv[:, keep], scale).mean(0)             # Eq. 4, t0
        if self.remain == 0:
            a = head_softmax(query[0, :, 0], kv[:, keep], scale).mean(0)                        # Eq. 4
            s = float(F.cosine_similarity(a, self._anchor, dim=0))                              # Eq. 5
            self.scores.append((step, s))
            if s < self.tau:
                full = reselect_scores(query[0, :, 0], kv, keep, scale, self.reselect)          # Eq. 6
                new = torch.zeros_like(keep)
                new[torch.topk(full, self.keep_n).indices] = True
                self._switch(keep | new)                                                        # Eq. 7
                self.remain = self.window
                self.triggers.append(step)
                self.readmitted.append(int((new & ~keep).sum()))
        else:
            self.remain -= 1
            if self.remain == 0:
                self._switch(keep)                                                              # revert

    def _switch(self, active: Tensor) -> None:
        """Change the visible set, either now or at the next step, depending on apply_from."""
        if self.apply_from == "same":
            self._set_active(active)
        else:
            self._pending = active

    def summary(self):
        """The policy's summary, with DSTP's settings, trigger steps, readmitted tokens and scores."""
        out = super().summary()
        ss = [s for _, s in self.scores]
        out.update(dstp_reselect=self.reselect, dstp_apply_from=self.apply_from,
                   dstp_triggers=len(self.triggers), dstp_trigger_steps=self.triggers[:200],
                   dstp_readmitted_mean=(sum(self.readmitted) / len(self.readmitted)) if self.readmitted else 0.0,
                   dstp_score_min=min(ss) if ss else None, dstp_score_mean=(sum(ss) / len(ss)) if ss else None)
        return out


class VisionPulse(MaskPolicy):
    """VisionPulse (Xu et al., ICML 2026): choose the visible image tokens again at every decode step.

    The prompt sees the whole image. At decode step s >= 1 the current token's attention at the anchor layer
    scores every image token (equation 2) and a temperature scaled softmax gives the budget (equations 5 to 7).
    From the start layer on, this one query attends to the kept image tokens and to all other keys. Nothing is
    removed from the KV cache, so the next step chooses from all image tokens again. The anchor layer's own
    queries and keys are computed from unmasked layers below it, so the scores equal those of a full pass over
    the same tokens."""
    name = "visionpulse"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, anchor_layer: int = 17, tau: float = 0.4,
                 keep_min: float = 0.05, keep_max: float = 0.10, start_layer: Optional[int] = None):
        """`anchor_layer` (l_a) gives the scores and is the first masked layer unless `start_layer` says otherwise.
        `tau` is the temperature of equation 6. `keep_min` and `keep_max` clamp the number of kept tokens, as
        shares of the image tokens (Section 5.2 of the paper). Layers are counted from 0."""
        super().__init__(visual, prompt_len)
        if int(anchor_layer) < 0:
            raise ValueError("anchor_layer must be >= 0")
        if not float(tau) > 0:
            raise ValueError(f"tau must be positive, got {tau}")
        if not 0.0 < float(keep_min) <= float(keep_max) <= 1.0:
            raise ValueError(f"need 0 < keep_min <= keep_max <= 1, got {keep_min} and {keep_max}")
        self.anchor_layer = int(anchor_layer)
        self.start_layer = self.anchor_layer if start_layer is None else int(start_layer)
        if self.start_layer < self.anchor_layer:
            raise ValueError("start_layer cannot be below anchor_layer: the set is chosen at the anchor layer")
        self.tau, self.keep_min, self.keep_max = float(tau), float(keep_min), float(keep_max)
        self.k_lo = min(self.n_vis, max(1, round(self.keep_min * self.n_vis)))
        self.k_hi = min(self.n_vis, max(self.k_lo, round(self.keep_max * self.n_vis)))
        self.count_layer = self.start_layer
        self.counts: List[int] = []          # kept tokens at decode steps 1, 2, ...
        self.masses: List[float] = []        # the temperature scaled visual attention mass at those steps
        self.record_sets = False             # tests set this to keep the chosen set of every step
        self.sets: List[Tensor] = []
        self._k = self.n_vis
        self._vis_hidden: Optional[Tensor] = None

    def observe(self, layer, module, query, key, pos0):
        """At the anchor layer of a decode step, choose this step's image tokens. The prefill chooses nothing."""
        if layer != self.anchor_layer:
            return
        n = query.shape[2]
        if pos0 < self.P:
            if pos0 != 0 or n != self.P:
                raise ValueError("VisionPulse runs step by step: teacher forced or chunked passes are not supported")
            return
        if n != 1:
            raise ValueError(f"VisionPulse expects one query per decode call, got {n}")
        z = head_logits(query[0, :, 0], key[0], _scale(module, query))                  # [H, L]
        score = torch.softmax(z, dim=-1)[:, self.vs:self.ve].mean(0)                    # Eq. 2
        mass = float(torch.softmax(z / self.tau, dim=-1)[:, self.vs:self.ve].sum(-1).max())   # Eqs. 5 to 7
        k = min(max(round(mass * self.n_vis), self.k_lo), self.k_hi)
        keep = torch.zeros(self.n_vis, dtype=torch.bool, device=score.device)
        top = torch.topk(score, k).indices                                              # Eq. 3
        keep[top] = True
        self._k, self._vis_hidden = k, ~keep
        self.counts.append(k)
        self.masses.append(mass)
        if self.record_sets:
            self.sets.append(torch.sort(top).values.cpu())

    def hidden(self, layer, pos0, n, L, device):
        """The tokens this decode step dropped, for its own query, from the start layer on."""
        if layer < self.start_layer or pos0 < self.P or self._k >= self.n_vis:
            return None
        return self.P, self._hidden_vector(L, device, self._vis_hidden), self.vs

    def visible_fraction(self, step: int) -> float:
        return 1.0 if step < 1 else self._k / self.n_vis

    def summary(self):
        """The policy's summary, with VisionPulse's settings and the mean share it kept over the pruned steps."""
        out = super().summary()
        steps = len(self.counts)
        out.update(vp_anchor_layer=self.anchor_layer, vp_start_layer=self.start_layer, vp_tau=self.tau,
                   vp_keep_min=self.keep_min, vp_keep_max=self.keep_max, vp_steps=steps,
                   vp_share=round(sum(self.counts) / steps / self.n_vis, 6) if steps else None,
                   vp_mass_mean=round(sum(self.masses) / steps, 5) if steps else None)
        return out


class ImageOff(MaskPolicy):
    """Hide the whole image from layer from_layer on, from decode step from_step on. With from_step=1 the prompt
    sees the image, so this is VisionPulse with a budget of zero (E030)."""
    name = "image_off"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, from_layer: int, from_step: int = 1):
        super().__init__(visual, prompt_len)
        if int(from_layer) < 0 or int(from_step) < 0:
            raise ValueError("from_layer and from_step must be >= 0")
        self.from_layer, self.from_step = int(from_layer), int(from_step)
        self.row_from = self.P - 1 + self.from_step
        self.count_layer = self.from_layer

    def hidden(self, layer, pos0, n, L, device):
        if layer < self.from_layer or pos0 + n - 1 < self.row_from:
            return None
        every = torch.ones(self.n_vis, dtype=torch.bool, device=device)
        return self.row_from, self._hidden_vector(L, device, every), self.vs

    def visible_fraction(self, step: int) -> float:
        return 0.0 if step >= self.from_step else 1.0


class RegionMask(MaskPolicy):
    """Hide the given image token positions from every step at or after from_step."""
    name = "region_mask"
    count_layer = 0

    def __init__(self, visual: Tuple[int, int], prompt_len: int, positions: Iterable[int], from_step: int,
                 layers: Optional[Iterable[int]] = None):
        """Hide the image tokens at `positions` (positions in the prompt) from decode step `from_step` on. `layers`
        limits this to some layers, and None means all of them."""
        super().__init__(visual, prompt_len)
        self.layers = None if layers is None else frozenset(int(l) for l in layers)   # None: every layer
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
        """What to hide in `layer` for the queries at positions pos0 to pos0+n-1. Returns None when nothing is
        hidden, and otherwise the first query row it applies to, the hidden keys and the first hidden position."""
        if pos0 + n - 1 < self.row_from or (self.layers is not None and layer not in self.layers):
            return None
        if self._vis_hidden is None or self._vis_hidden.device != torch.device(device):
            h = torch.zeros(self.n_vis, dtype=torch.bool, device=device)
            h[torch.tensor(self.positions, device=device) - self.vs] = True
            self._vis_hidden = h
        return self.row_from, self._hidden_vector(L, device, self._vis_hidden), self.positions[0]

    def visible_fraction(self, step: int) -> float:
        if self.layers is not None and self.count_layer not in self.layers:
            return 1.0
        return 1.0 - len(self.positions) / self.n_vis if step >= self.from_step else 1.0


def keep_count(n_vis: int, keep_ratio: float) -> int:
    """How many of n_vis tokens a keep ratio stands for, at least 1. Every 25 % selection method uses this count."""
    return min(int(n_vis), max(1, round(float(keep_ratio) * int(n_vis))))


def random_keep(n_vis: int, keep_n: int, seed: int) -> Tensor:
    """A uniformly random set of `keep_n` of `n_vis` visual tokens, fixed by `seed` (bool [n_vis], on CPU)."""
    g = torch.Generator().manual_seed(int(seed))
    keep = torch.zeros(int(n_vis), dtype=torch.bool)
    keep[torch.randperm(int(n_vis), generator=g)[:int(keep_n)]] = True
    return keep


def divprune_keep(features: Tensor, keep_n: int) -> Tensor:
    """DivPrune's selection (Alvar et al., CVPR 2025, arXiv 2503.02175, Algorithm 1).

    It builds a set of tokens that differ from each other as much as possible, with distance d = 1 - cosine.
    The first pick is the token whose nearest neighbour is farthest away. Each next pick is the token farthest
    from the set chosen so far, where the distance to the set means the distance to its closest member.

    features has shape [n_vis, d] and holds the projector outputs, the image tokens as the language model
    receives them. The result is a boolean vector of length n_vis. Written from the paper and later compared
    with the authors' code (vbdi/divprune), which picks the same way."""
    x = F.normalize(features.float(), dim=-1)
    n = x.shape[0]
    keep_n = int(keep_n)
    if not 1 <= keep_n <= n:
        raise ValueError(f"keep_n must be in [1, {n}], got {keep_n}")
    d = 1.0 - x @ x.T                                                   # [n, n]
    d.fill_diagonal_(float("inf"))
    first = int(torch.argmax(d.min(dim=1).values))
    d.fill_diagonal_(0.0)
    keep = torch.zeros(n, dtype=torch.bool, device=x.device)
    keep[first] = True
    to_set = d[:, first].clone()                                        # distance of each token to the kept set
    for _ in range(keep_n - 1):
        cand = to_set.masked_fill(keep, float("-inf"))
        k = int(torch.argmax(cand))
        keep[k] = True
        to_set = torch.minimum(to_set, d[:, k])
    return keep


class KeepSet(FastV):
    """FastV's masking with a kept set chosen before the prefill (random or DivPrune, E016 to E020).

    The masked layers, the masked rows and the number of kept tokens are the same as FastV's at that ratio, so
    only the choice of tokens differs. k_layer=0 hides the dropped tokens in every layer, which is where
    DivPrune itself removes them (before the language model)."""
    name = "keep_set"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, keep: Tensor, k_layer: int = 2):
        """`keep` is a bool mask over the image tokens that is chosen before generation (at random or by DivPrune).
        It applies from layer `k_layer` on, as FastV's set does."""
        keep = torch.as_tensor(keep, dtype=torch.bool).flatten()
        n_vis = int(visual[1]) - int(visual[0])
        if keep.numel() != n_vis or not bool(keep.any()):
            raise ValueError(f"keep must be a non-empty bool mask over the {n_vis} visual tokens")
        if int(k_layer) < 0:
            raise ValueError("k_layer must be >= 0")
        super().__init__(visual, prompt_len, float(keep.sum()) / n_vis, max(1, int(k_layer)))
        self.k_layer = self.count_layer = int(k_layer)
        self.keep_n = int(keep.sum())
        self.keep = keep
        self._set_active(keep)

    def observe(self, layer, module, query, key, pos0):
        pass

    def hidden(self, layer, pos0, n, L, device):
        if self.keep.device != torch.device(device):
            self.keep = self.keep.to(device)
            self._set_active(self.keep)
        return super().hidden(layer, pos0, n, L, device)


class NullMask(MaskPolicy):
    """Hides nothing, but recomputes the rows from step `from_step` on through the boolean-mask kernel, as a
    masked pass does. Its difference from the unmasked pass is the kernel's round-off: the floor of E015's KL."""
    name = "null_mask"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, from_step: int = 0):
        super().__init__(visual, prompt_len)
        self.row_from = self.P - 1 + int(from_step)

    def hidden(self, layer, pos0, n, L, device):
        if pos0 + n - 1 < self.row_from:
            return None
        return self.row_from, self._hidden_vector(L, device, torch.zeros(self.n_vis, dtype=torch.bool,
                                                                          device=device)), self.vs


class FastVCutoff(FastV):
    """FastV, and from decode step cut_step on the whole image is hidden from every step in every layer (E022).
    Before the cut it behaves exactly like FastV."""
    name = "fastv_cutoff"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, keep_ratio: float, cut_step: int, k_layer: int = 2):
        super().__init__(visual, prompt_len, keep_ratio, k_layer)
        if int(cut_step) < 0:
            raise ValueError("cut_step must be >= 0")
        self.cut_step = int(cut_step)
        self.row_cut = self.P - 1 + self.cut_step

    def hidden(self, layer, pos0, n, L, device):
        """FastV's set for the rows before the cut step, and the whole image hidden from the cut step on."""
        last = pos0 + n - 1
        if last < self.row_cut:                                   # every row of this call comes before the cut
            return super().hidden(layer, pos0, n, L, device)
        every = torch.ones(self.n_vis, dtype=torch.bool, device=device)
        if layer < self.k_layer or pos0 >= self.row_cut:          # FastV hides nothing here, or all rows are past it
            return self.row_cut, self._hidden_vector(L, device, every), self.vs
        # a call that spans the cut in a pruned layer (a prefill when the cut is step 0, a forced close's prefill, a
        # teacher-forced pass): FastV's set for the rows before the cut, the whole image from the cut on
        act = self.active().to(device)
        hid = (~act)[None, :].repeat(last - self.row_from + 1, 1)
        hid[self.row_cut - self.row_from:] = True
        return self.row_from, hid, self.vs

    def visible_fraction(self, step: int) -> float:
        return 0.0 if step >= self.cut_step else super().visible_fraction(step)

    def summary(self):
        return {**super().summary(), "cut_step": self.cut_step}


class RegionWindow(RegionMask):
    """RegionMask for decode steps [from_step, to_step) only: the rows from `to_step` on see the region again
    (E015 Amendment 2). In every layer, or only in `layers`."""
    name = "region_window"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, positions: Iterable[int], from_step: int,
                 to_step: int, layers: Optional[Iterable[int]] = None):
        super().__init__(visual, prompt_len, positions, from_step, layers)
        if int(to_step) <= int(from_step):
            raise ValueError("to_step must be after from_step")
        self.to_step = int(to_step)
        self.row_to = self.P - 1 + self.to_step

    def hidden(self, layer, pos0, n, L, device):
        """The region mask, but only for the rows before the window ends at `row_to`."""
        if pos0 >= self.row_to:                                   # every row of this call is past the window
            return None
        spec = super().hidden(layer, pos0, n, L, device)
        last = pos0 + n - 1
        if spec is None or last < self.row_to:
            return spec
        row_from, _, first = spec                                 # the call spans the window's end: per row
        hid = self._vis_hidden[None, :].repeat(last - row_from + 1, 1)
        hid[self.row_to - row_from:] = False
        return row_from, hid, first

    def visible_fraction(self, step: int) -> float:
        return 1.0 if step >= self.to_step else super().visible_fraction(step)


class QuestionBlock(MaskPolicy):
    """Hide the image from the prompt text that follows it (positions from the image end up to P-2).

    The question and the chat template then cannot pass on anything they read from the image. Decode steps still
    see the image unless from_step is set, in which case it is hidden from that step on (E015 Amendment 2)."""
    name = "question_block"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, from_step: Optional[int] = None):
        """With `from_step` None only the prompt text after the image is blocked from reading it. A step number also
        blocks every decode query from that step on."""
        super().__init__(visual, prompt_len)
        if self.ve >= self.P - 1:
            raise ValueError("QuestionBlock needs prompt text between the image and the last prompt row")
        if from_step is not None and int(from_step) < 0:
            raise ValueError("from_step must be >= 0")
        self.from_step = None if from_step is None else int(from_step)
        self.row_cut = None if from_step is None else self.P - 1 + int(from_step)

    def hidden(self, layer, pos0, n, L, device):
        """The rows of this call that may not read the image: the prompt text after it (all but the last prompt
        position) and the decode steps from the cut on."""
        last = pos0 + n - 1
        start = max(pos0, self.ve)
        if last < start:
            return None
        r = torch.arange(start, last + 1, device=device)
        rows = r < self.P - 1                                     # the prompt text after the image
        if self.row_cut is not None:
            rows |= r >= self.row_cut
        idx = torch.nonzero(rows)
        if idx.numel() == 0:
            return None
        k = int(idx[0])
        if bool(rows[k:].all()):                                  # hidden from row start + k to the end of the call
            return start + k, self._hidden_vector(L, device, torch.ones(self.n_vis, dtype=torch.bool,
                                                                         device=device)), self.vs
        return start + k, rows[k:, None].expand(-1, self.n_vis).clone(), self.vs

    def visible_fraction(self, step: int) -> float:
        return 0.0 if self.from_step is not None and step >= self.from_step else 1.0

    def summary(self):
        return {**super().summary(), "question_block": True, "from_step": self.from_step}


def random_windows(n_windows: int, n_steps: int, window: int, gen: torch.Generator, first: int = 1) -> List[int]:
    """Pick up to n_windows window starts in [first, n_steps) at random, at least window + 1 steps apart.

    That is the spacing of DSTP's own triggers, because detection resumes window + 1 steps after a trigger.
    Fewer starts are returned when they do not all fit. To make every valid placement equally likely, the code
    removes the required gaps, draws distinct positions in the smaller range and then puts the gaps back."""
    gap = window + 1
    m = max(0, min(int(n_windows), (n_steps - first + window) // gap))
    if m == 0:
        return []
    room = n_steps - first - (m - 1) * window
    u = sorted(torch.randperm(room, generator=gen)[:m].tolist())
    return [first + uk + k * window for k, uk in enumerate(u)]


class TeacherForcedDSTP(FastV):
    """DSTP's schedule replayed on a fixed trace, in one pass over the prompt and the trace without its last token.
    Rows P-1 to P+T-2 are decode steps 0 to T-1. Tests compare it with DSTP running step by step.

    windows chooses which windows are applied:
        "all"     DSTP's own windows.
        "early"   only the windows that start before step `split`.
        "late"    only the windows that start at step `split` or later.
        "random"  as many windows as DSTP opened, at random starts seeded by `seed`. Each one still adds the top
                  tokens of its own step's attention, so only the timing is random."""
    name = "dstp_tf"

    def __init__(self, visual: Tuple[int, int], prompt_len: int, keep_ratio: float, k_layer: int = 2,
                 tau: float = 0.75, window: int = 20, signal_layer: Optional[int] = None, windows: str = "all",
                 split: Optional[int] = None, seed: int = 0, chunk: int = 512, reselect: str = "per_set",
                 apply_from: str = "next"):
        """`windows` chooses which of DSTP's windows to apply: all of them, only those before `split`, only those
        from `split` on, or the same number at random steps drawn with `seed`. `chunk` is the number of steps
        scored at once."""
        super().__init__(visual, prompt_len, keep_ratio, k_layer)
        if reselect not in RESELECT:
            raise ValueError(f"reselect must be one of {RESELECT}, got {reselect!r}")
        if apply_from not in APPLY_FROM:
            raise ValueError(f"apply_from must be one of {APPLY_FROM}, got {apply_from!r}")
        self.reselect, self.apply_from = reselect, apply_from
        if windows not in ("all", "early", "late", "random"):
            raise ValueError(f"windows must be all, early, late or random, got {windows!r}")
        if windows in ("early", "late") and split is None:
            raise ValueError(f"windows={windows!r} needs a split step")
        if int(window) < 1:
            raise ValueError("window (L) must be >= 1")
        self.tau, self.window = float(tau), int(window)
        self.signal_layer = self.k_layer - 1 if signal_layer is None else int(signal_layer)
        if self.signal_layer >= self.k_layer:
            raise ValueError("the signal layer must be below K: the schedule is read before any masking")
        self.windows, self.split, self.seed, self.chunk = windows, split, int(seed), int(chunk)
        self.scores: List[float] = []                # per step (step 0 is the anchor, score 1)
        self.dstp_triggers: List[int] = []           # DSTP's own trigger steps on this trace
        self.triggers: List[int] = []                # the window starts this variant applies
        self.readmitted: List[int] = []
        self._rows_hidden: Optional[Tensor] = None   # bool [n_rows, n_vis], row r = query position r
        self._first_vis_hidden: Optional[int] = None
        self._T = 0

    def observe(self, layer, module, query, key, pos0):
        """Replay DSTP over a whole trace in one teacher forced pass. At the signal layer this scores every step,
        finds the triggers, chooses the windows and builds the set of hidden tokens for every row."""
        FastV.observe(self, layer, module, query, key, pos0)
        if layer != self.signal_layer:
            return
        n = query.shape[2]
        if pos0 != 0 or n < self.P:
            raise ValueError("TeacherForcedDSTP runs one teacher-forced pass over prompt + trace")
        if self.keep is None:
            raise RuntimeError("TeacherForcedDSTP: no FastV ranking (the signal layer must not come before K-1)")
        from ..eval.step_signals import dstp_triggers

        T = n - self.P + 1
        scale = _scale(module, query)
        kv = key[0, :, self.vs:self.ve]
        keep = self.keep
        kept = []
        for a in range(0, T, self.chunk):                            # Eq. 4 for every step, in chunks
            q = query[0, :, self.P - 1 + a:self.P - 1 + min(T, a + self.chunk)]
            kept.append(multi_head_softmax(q, kv[:, keep], scale).mean(0))
        att = torch.cat(kept)                                        # [T, n_keep]
        anchor = att[0]
        sc = F.cosine_similarity(att, anchor[None], dim=1)           # Eq. 5
        self.scores = [float(v) for v in sc.cpu()]
        self.dstp_triggers = dstp_triggers(self.scores, self.tau, self.window, first=1)
        if self.windows == "all":
            starts = list(self.dstp_triggers)
        elif self.windows == "early":
            starts = [s for s in self.dstp_triggers if s < int(self.split)]
        elif self.windows == "late":
            starts = [s for s in self.dstp_triggers if s >= int(self.split)]
        else:
            gen = torch.Generator().manual_seed(self.seed)
            starts = random_windows(len(self.dstp_triggers), T, self.window, gen)
        active = keep[None, :].repeat(n, 1)                          # rows before step 0: the prefill set
        for s in starts:                                             # Eq. 1/6/7 at each window start
            full = reselect_scores(query[0, :, self.P - 1 + s], kv, keep, scale, self.reselect)   # Eq. 6
            new = torch.zeros_like(keep)
            new[torch.topk(full, self.keep_n).indices] = True
            r0 = self.P - 1 + s + (1 if self.apply_from == "next" else 0)
            active[r0:min(n, r0 + self.window)] |= new
            self.readmitted.append(int((new & ~keep).sum()))
        self.triggers = starts
        self._T = T
        hid = ~active
        self._rows_hidden = hid
        cols = torch.nonzero(hid.any(0))
        self._first_vis_hidden = self.vs + int(cols[0]) if cols.numel() else None

    def hidden(self, layer, pos0, n, L, device):
        """The hidden sets that observe built, for layers from K on."""
        if layer < self.k_layer:
            return None
        if self._rows_hidden is None:
            raise RuntimeError("TeacherForcedDSTP: the signal layer has not run")
        if self._first_vis_hidden is None:
            return None
        return 0, self._rows_hidden, self._first_vis_hidden

    def visible_fraction(self, step: int) -> float:
        if self._rows_hidden is None:
            return 1.0
        return 1.0 - float(self._rows_hidden[self.P - 1 + step].sum()) / self.n_vis

    def summary(self):
        """The policy's summary, with DSTP's trigger count and the windows that were applied."""
        out = super().summary()
        out.update(dstp_reselect=self.reselect, dstp_apply_from=self.apply_from,
                   dstp_triggers=len(self.dstp_triggers), windows=self.windows,
                   windows_applied=len(self.triggers),
                   window_starts=self.triggers[:200],
                   dstp_readmitted_mean=(sum(self.readmitted) / len(self.readmitted)) if self.readmitted else 0.0)
        return out


class StepProbe:
    """Log two attention signals at chosen layers for every decode step (G13, G14). It changes nothing.

    rvis_cos  cosine similarity between the step's attention over the image tokens (softmax over image tokens
              only, averaged over heads) and that of step 0. This is DSTP's detection score without pruning.
    key_mass  the share of the step's attention that falls on key_positions, computed without any mask. Under a
              region mask this is what the step would give the hidden region, not what it receives. When the
              positions are the whole image (G14), it is the step's attention on the image.
    seen_mass the share of the step's attention that falls on the image tokens it can see (E027), recorded with
              record_seen=True. Under FastV the pruned tokens are taken out from layer K on, as the mask does."""

    def __init__(self, visual: Tuple[int, int], prompt_len: int, layers: Sequence[int],
                 key_positions: Optional[Sequence[int]] = None, policy: Optional["FastV"] = None,
                 record_seen: bool = False):
        """`layers` are the layers to record. `key_positions` is an optional region whose share of the attention is
        recorded too. `policy` is the FastV policy in force, if any, for seen_mass."""
        self.vs, self.ve, self.P = int(visual[0]), int(visual[1]), int(prompt_len)
        self.layers = sorted({int(l) for l in layers})
        self.key = sorted({int(p) for p in key_positions}) if key_positions else []
        self._anchor: Dict[int, Tensor] = {}
        self._cos: Dict[int, List[Tensor]] = {l: [] for l in self.layers}
        self._mass: Dict[int, List[Tensor]] = {l: [] for l in self.layers}
        self._key_idx: Optional[Tensor] = None
        self.policy, self.record_seen = policy, bool(record_seen)
        self._seen: Dict[int, List[Tensor]] = {l: [] for l in self.layers}

    def observe(self, layer, module, query, key, pos0):
        """At every decode step, record how similar the attention over the image is to that of the last prompt
        position, and the attention mass on the key region when one was given."""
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
            if self._key_idx is None and not self.record_seen:
                continue
            heads = head_softmax(q, key[0, :, :p + 1], scale)                        # [H, p+1]
            if self._key_idx is not None:
                self._mass[layer].append(heads.mean(0)[self._key_idx].sum())
            if self.record_seen:
                self._seen[layer].append(self._seen_share(layer, heads).mean())

    def _seen_share(self, layer: int, heads: Tensor) -> Tensor:
        """Per head, the share of attention on visible image tokens. Removing keys from a softmax is the same as
        dividing by the weight that is left."""
        image = heads[:, self.vs:self.ve]
        pol = self.policy
        if pol is None or layer < pol.k_layer:
            return image.sum(-1)
        act = pol.active().to(heads.device)
        hidden = (image * ~act).sum(-1)
        return (image * act).sum(-1) / (heads.sum(-1) - hidden).clamp_min(1e-12)

    def result(self) -> Dict[str, Dict[str, List[float]]]:
        def to_list(xs: List[Tensor]) -> List[float]:
            return [round(float(v), 5) for v in torch.stack(xs).cpu()] if xs else []
        out = {"rvis_cos": {str(l): to_list(v) for l, v in self._cos.items()},
               "key_mass": {str(l): to_list(v) for l, v in self._mass.items()} if self.key else {}}
        if self.record_seen:
            out["seen_mass"] = {str(l): to_list(v) for l, v in self._seen.items()}
        return out


class VisualKeyMasking:
    """Context manager that applies a `MaskPolicy` (and read-only observers) inside a Qwen3-VL forward."""

    def __init__(self, model, policy: Optional[MaskPolicy] = None, observers: Sequence = (), chunk: int = 256):
        """`policy` decides what to hide, `observers` only record, and `chunk` is the number of masked query rows in
        one kernel call."""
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
        """Replace the model's attention function with one that applies the mask. Leaving the block puts the old one
        back."""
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
        """The replacement attention function: show the call to observers and the policy, then mask only the rows
        that need it."""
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
        per_row = hidden.dim() == 2           # [rows, n_vis]: row r is query position row_from + r (TeacherForcedDSTP)
        if per_row and pos0 + n - int(row_from) > hidden.shape[0]:
            raise ValueError(f"per-row hidden set covers {hidden.shape[0]} rows, the call needs {pos0 + n - row_from}")
        parts = []
        for a in range(a0, n, self.chunk):
            b = min(n, a + self.chunk)
            qpos = pos0 + torch.arange(a, b, device=key.device)
            if per_row:
                hid = torch.zeros(b - a, L, dtype=torch.bool, device=key.device)
                hid[:, pol.vs:pol.ve] = hidden[(qpos - int(row_from)).to(hidden.device)].to(key.device)
                allowed = (kpos[None, :] <= qpos[:, None]) & ~hid
            else:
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
