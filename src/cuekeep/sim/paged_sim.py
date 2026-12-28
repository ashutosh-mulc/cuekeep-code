"""A simulation of region paging inside Qwen3-VL, using masks only, on a fixed trace (E004, gate G4). Part of
the paging work, which was dropped (decisions/0009).

All keys stay on the GPU. In the paged layers each decode query is recomputed in float32 over the text keys,
the image tokens its policy keeps exactly, and one stand-in per other region (mean key and value, with a
log of the region size added to its logit). Prompt positions keep full attention. Comparing the next token
distributions with those of the full cache on the same trace isolates the effect of paging.

Policies:
    AllResident    everything exact, which checks the hook against the full model
    StandinsOnly   every region as its stand-in
    RandomRegions  a fixed random set of regions exact
    Oracle         at each step the regions with the most true attention
    CueKeep        the slot pool policy run causally: the pool is filled at the end of the prefill, each step's
                   query scores the regions and fetches arrive after `lookahead` steps
    PruneOnce      FastV style: keep the most attended tokens and drop the rest"""

from __future__ import annotations

from typing import Self

import torch
from torch import Tensor

from ..analysis.capture import _text_attention_modules
from ..cache.paged_visual_cache import SlotPool
from ..cache.pooling import demand_scores, exact_region_log_mass, pool_regions, region_log_shares


class LayerContext:
    """What a policy may look at, for one paged layer in one teacher-forced forward."""

    def __init__(
        self,
        layer: int,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        visual: tuple[int, int],
        prompt_len: int,
        region_ids: Tensor,
        scale: float,
        chunk: int = 128,
    ):
        """`q`, `k` and `v` are one layer's queries, keys and values over the whole trace."""
        self.layer, self.q, self.k, self.v = layer, q, k, v  # [H, L, d], [kvh, L, d]
        self.vs, self.ve = visual
        self.P, self.L = prompt_len, q.shape[1]
        self.T = self.L - self.P  # decode steps simulated
        self.H, self.kvh, self.d = q.shape[0], k.shape[0], q.shape[-1]
        self.grp = self.H // self.kvh
        self.rid = region_ids.to(q.device)
        self.R = int(self.rid.max()) + 1
        self.n_vis = self.ve - self.vs
        self.scale, self.chunk = scale, chunk
        self.pooled = pool_regions(k[:, self.vs : self.ve].float(), v[:, self.vs : self.ve].float(), self.rid, self.R)
        self._not_visual = torch.ones(self.L, dtype=torch.bool, device=q.device)
        self._not_visual[self.vs : self.ve] = False
        self._pos = torch.arange(self.L, device=q.device)

    def decode_positions(self, with_prefill: bool = False) -> Tensor:
        return torch.arange(self.P - 1 if with_prefill else self.P, self.L, device=self.q.device)

    def _qg(self, pos: Tensor) -> Tensor:  # [kvh, grp x n, d], where head h is kv head x grp + i
        return self.q[:, pos].float().reshape(self.kvh, self.grp * pos.numel(), self.d)

    def _ungroup(self, x: Tensor, n: int) -> Tensor:  # from [kvh, grp x n, ...] to [H, n, ...]
        return x.reshape(self.H, n, *x.shape[2:])

    def other_lse(self, pos: Tensor) -> Tensor:
        """For each query, the log of the summed attention weights on the non image keys before it. Shape [H, n]."""
        out = []
        kf = self.k.float()
        for c in range(0, pos.numel(), self.chunk):
            p = pos[c : c + self.chunk]
            logits = self.scale * (self._qg(p) @ kf.transpose(-1, -2))
            allowed = (self._pos[None, :] <= p[:, None]) & self._not_visual[None, :]
            logits = logits.masked_fill(~allowed.repeat(self.grp, 1)[None], float("-inf"))
            out.append(self._ungroup(torch.logsumexp(logits, -1), p.numel()))
        return torch.cat(out, dim=1)

    def exact_shares(self, pos: Tensor) -> Tensor:
        """[H, n, R] true per-head log attention share of each region."""
        out = []
        kv = self.k[:, self.vs : self.ve].float()
        for c in range(0, pos.numel(), self.chunk):
            p = pos[c : c + self.chunk]
            mass = exact_region_log_mass(self._qg(p), kv, self.rid, self.R, self.scale)
            out.append(self._ungroup(mass, p.numel()))
        mass = torch.cat(out, dim=1)
        return region_log_shares(mass, self.other_lse(pos))

    def estimated_shares(self, pos: Tensor, cov_mode: str = "capped") -> Tensor:
        """[H, n, R] per-head log shares estimated from the stand-ins (what CueKeep can see)."""
        s = demand_scores(self._qg(pos), self.pooled, self.scale, cov_mode=cov_mode)
        return region_log_shares(self._ungroup(s, pos.numel()), self.other_lse(pos))


# ----------------------------------------------------------------------------- policies


def _budget_regions(R: int, frac: float) -> int:
    return max(1, min(R, round(frac * R)))


class Policy:
    """A rule for which image tokens are kept exactly at each step."""

    standins = True
    name = "policy"

    def residency(self, ctx: LayerContext) -> tuple[Tensor, Tensor, dict[str, float]]:
        """Which tokens are exact and which stand-ins are used at each step, plus statistics."""
        raise NotImplementedError

    @staticmethod
    def _from_regions(ctx: LayerContext, resident: Tensor) -> tuple[Tensor, Tensor]:
        return resident[:, ctx.rid], ~resident


class AllResident(Policy):
    name = "all_resident"

    def residency(self, ctx):
        dev = ctx.q.device
        return (
            torch.ones(1, ctx.n_vis, dtype=torch.bool, device=dev),
            torch.zeros(1, ctx.R, dtype=torch.bool, device=dev),
            {"exact_frac": 1.0},
        )


class StandinsOnly(Policy):
    name = "standins_only"

    def residency(self, ctx):
        resident = torch.zeros(1, ctx.R, dtype=torch.bool, device=ctx.q.device)
        tok, use = self._from_regions(ctx, resident)
        return tok, use, {"exact_frac": 0.0, "entries": ctx.R}


class RandomRegions(Policy):
    """A fixed random set of regions stays exact."""

    name = "random_regions"

    def __init__(self, frac: float, seed: int):
        self.frac, self.seed = frac, seed

    def residency(self, ctx):
        C = _budget_regions(ctx.R, self.frac)
        gen = torch.Generator().manual_seed(self.seed * 1000 + ctx.layer)
        resident = torch.zeros(1, ctx.R, dtype=torch.bool)
        resident[0, torch.randperm(ctx.R, generator=gen)[:C]] = True
        tok, use = self._from_regions(ctx, resident.to(ctx.q.device))
        return tok, use, {"regions_resident": C}


class Oracle(Policy):
    """At each step the regions with the most true attention are exact."""

    name = "oracle"

    def __init__(self, frac: float):
        self.frac = frac

    def residency(self, ctx):
        C = _budget_regions(ctx.R, self.frac)
        mass = ctx.exact_shares(ctx.decode_positions()).exp().sum(0)  # [T, R]
        idx = torch.topk(mass, C, dim=-1).indices
        resident = torch.zeros_like(mass, dtype=torch.bool).scatter_(-1, idx, True)
        tok, use = self._from_regions(ctx, resident)
        return tok, use, {"regions_resident": C}


class CueKeep(Policy):
    """The slot pool policy, run causally."""

    name = "cuekeep"

    def __init__(self, frac: float, method: dict):
        self.frac, self.m = frac, method

    def residency(self, ctx):
        """Score the regions with each step's query and let the pool fetch them with a delay."""
        m = self.m
        C = _budget_regions(ctx.R, self.frac)
        shares = ctx.estimated_shares(ctx.decode_positions(with_prefill=True), m.get("cov_mode", "capped"))
        if m.get("score_agg", "max") == "max":
            agg = shares.amax(0)
        else:
            agg = torch.logsumexp(shares, 0) - torch.log(torch.tensor(float(ctx.H)))
        agg = agg.float().cpu()  # [T+1, R]: one sync per layer
        pool = SlotPool(
            capacity=C,
            fetch_budget=int(m.get("fetch_budget", 2)),
            ema_decay=float(m.get("ema_decay", 0.9)),
            min_residency=int(m.get("min_residency", 4)),
            admit_margin=float(m.get("admit_margin", 0.0)),
        )
        refresh, lookahead = int(m.get("refresh_every", 1)), int(m.get("lookahead", 1))
        fetch_budget = pool.fetch_budget
        committed, pending, fetches = set(), [], 0
        resident = torch.zeros(ctx.T, ctx.R, dtype=torch.bool)

        def plan(row: int, t: int) -> None:
            """Run the pool on one row of scores and queue its fetches."""
            nonlocal pending, fetches
            f, ev = pool.plan(agg[row], t)
            for r, _ in ev:
                committed.discard(r)
                pending = [x for x in pending if x[0] != r]
            pending += [(r, t + max(lookahead, 1)) for r, _ in f]
            fetches += len(f)

        pool.fetch_budget = C if m.get("prefill_fill", True) else fetch_budget
        plan(0, -1)  # end of prefill: score with the last prompt query
        pool.fetch_budget = fetch_budget
        for t in range(ctx.T):
            still = []
            for r, ready in pending:
                (committed.add(r) if ready <= t else still.append((r, ready)))
            pending = still
            if committed:
                resident[t, list(committed)] = True
            if t % refresh == 0:
                plan(t + 1, t)  # after step t's attention, with step t's query
        tok, use = self._from_regions(ctx, resident.to(ctx.q.device))
        return (
            tok,
            use,
            {
                "regions_resident": float(resident.sum(1).float().mean()),
                "capacity": C,
                "fetches_per_step": fetches / max(ctx.T, 1),
            },
        )


class PruneOnce(Policy):
    """FastV style: keep the most attended tokens for the whole trace."""

    name = "prune_once"
    standins = False

    def __init__(self, frac: float):
        self.frac = frac

    def residency(self, ctx):
        """Keep the tokens that the last prompt position attends to most, with as many entries as CueKeep would use."""
        C = _budget_regions(ctx.R, self.frac)
        K = min(ctx.n_vis, round(self.frac * ctx.n_vis + (ctx.R - C)))  # CueKeep's entries: exact + stand-ins
        p = torch.tensor([ctx.P - 1], device=ctx.q.device)
        logits = ctx.scale * (ctx._qg(p) @ ctx.k.float().transpose(-1, -2))  # [kvh, grp, L]
        logits = logits.masked_fill((ctx._pos > ctx.P - 1)[None, None], float("-inf"))
        attn = torch.softmax(logits, -1)[..., ctx.vs : ctx.ve].sum((0, 1))  # [n_vis], heads summed
        keep = torch.zeros(1, ctx.n_vis, dtype=torch.bool, device=ctx.q.device)
        keep[0, torch.topk(attn, K).indices] = True
        return keep, torch.zeros(1, ctx.R, dtype=torch.bool, device=ctx.q.device), {"tokens_kept": K}


# ----------------------------------------------------------------------------- attention


def paged_attention(ctx: LayerContext, tok_keep: Tensor, pooled_use: Tensor, standins: bool) -> Tensor:
    """Attention output [H, T, d] (float32) of the decode queries under the given residency."""
    kf = torch.cat([ctx.k.float(), ctx.pooled.keys.float()], dim=1)  # [kvh, L+R, d]
    vf = torch.cat([ctx.v.float(), ctx.pooled.values.float()], dim=1)
    log_m = ctx.pooled.log_m.float().to(kf.device)
    pos = ctx.decode_positions()
    out = []
    for c in range(0, pos.numel(), ctx.chunk):
        p = pos[c : c + ctx.chunk]
        t = p - ctx.P
        n = p.numel()
        mask = torch.zeros(n, ctx.L + ctx.R, device=kf.device)
        mask[:, : ctx.L] = torch.where(ctx._pos[None, :] <= p[:, None], 0.0, float("-inf"))
        keep = tok_keep[t] if tok_keep.shape[0] > 1 else tok_keep.expand(n, -1)
        mask[:, ctx.vs : ctx.ve] = mask[:, ctx.vs : ctx.ve].masked_fill(~keep, float("-inf"))
        use = pooled_use[t] if pooled_use.shape[0] > 1 else pooled_use.expand(n, -1)
        if standins:
            mask[:, ctx.L :] = torch.where(use, log_m[None, :], torch.tensor(float("-inf"), device=kf.device))
        else:
            mask[:, ctx.L :] = float("-inf")
        logits = ctx.scale * (ctx._qg(p) @ kf.transpose(-1, -2)) + mask.repeat(ctx.grp, 1)[None]
        out.append(ctx._ungroup(torch.softmax(logits, -1) @ vf, n))
    return torch.cat(out, dim=1)


class PagingSimulation:
    """Context manager: during a teacher-forced forward over prompt + trace, replace the decode-position
    attention of `layers` with `paged_attention` under `policy`. Prompt positions are untouched."""

    def __init__(
        self,
        model,
        layers,
        visual: tuple[int, int],
        prompt_len: int,
        region_ids: Tensor,
        policy: Policy,
        chunk: int = 128,
    ):
        """`layers` are the paged layers and `policy` chooses what is exact."""
        mods = _text_attention_modules(model)
        missing = [l for l in layers if l not in mods]
        if missing:
            raise ValueError(f"layers {missing} not in the model (it has {len(mods)} text layers)")
        self.targets = {id(mods[l]): l for l in layers}
        self.impl = next(iter(mods.values())).config._attn_implementation or "sdpa"
        self.visual, self.P, self.region_ids, self.policy, self.chunk = visual, prompt_len, region_ids, policy, chunk
        self.stats: dict[int, dict[str, float]] = {}

    def __enter__(self) -> Self:
        """Install the paged attention function for the chosen layers."""
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        if self.impl == "eager" or self.impl not in ALL_ATTENTION_FUNCTIONS:
            raise ValueError(f"PagingSimulation needs a registered attention kernel such as 'sdpa', got {self.impl!r}")
        self._registry = ALL_ATTENTION_FUNCTIONS
        self._had_local = self.impl in ALL_ATTENTION_FUNCTIONS._local_mapping
        self._prev = ALL_ATTENTION_FUNCTIONS._local_mapping.get(self.impl)
        base = ALL_ATTENTION_FUNCTIONS[self.impl]

        def wrapped(module, query, key, value, attention_mask, **kwargs):
            out, weights = base(module, query, key, value, attention_mask, **kwargs)
            layer = self.targets.get(id(module))
            if layer is not None and query.shape[2] > self.P:
                self._apply(layer, module, query, key, value, out)
            return out, weights

        ALL_ATTENTION_FUNCTIONS[self.impl] = wrapped
        return self

    def __exit__(self, *exc) -> None:
        if self._had_local:
            self._registry[self.impl] = self._prev
        else:
            del self._registry[self.impl]

    @torch.no_grad()
    def _apply(self, layer, module, query, key, value, out) -> None:
        """Recompute the decode positions of one layer with paging and write them into the output."""
        if query.shape[0] != 1:
            raise ValueError("PagingSimulation supports batch size 1")
        ctx = LayerContext(
            layer,
            query[0],
            key[0],
            value[0],
            self.visual,
            self.P,
            self.region_ids,
            float(getattr(module, "scaling", query.shape[-1] ** -0.5)),
            self.chunk,
        )
        tok_keep, pooled_use, stats = self.policy.residency(ctx)
        att = paged_attention(ctx, tok_keep, pooled_use, self.policy.standins)  # [H, T, d]
        out[0, ctx.P :] = att.transpose(0, 1).to(out.dtype)
        self.stats[layer] = stats


# ----------------------------------------------------------------------------- comparison


@torch.no_grad()
def compare_next_token(h_ref: Tensor, h: Tensor, lm_head, chunk: int = 256) -> dict[str, Tensor]:
    """The KL divergence from the reference and the top 1 agreement of the next token at each position."""
    kls, agree = [], []
    for c in range(0, h_ref.shape[0], chunk):
        lp_ref = torch.log_softmax(lm_head(h_ref[c : c + chunk]).float(), -1)
        lp = torch.log_softmax(lm_head(h[c : c + chunk]).float(), -1)
        kls.append((lp_ref.exp() * (lp_ref - lp)).sum(-1).clamp_min(0).cpu())
        agree.append((lp_ref.argmax(-1) == lp.argmax(-1)).cpu())
    return {"kl": torch.cat(kls), "top1": torch.cat(agree)}
