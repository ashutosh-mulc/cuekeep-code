"""Per-step signals from the runner's step logs (`steps.jsonl.gz`), for the DSTP-detector gate G15 (E014).

A step record (conditions/runner.py) holds, per decode step s = 0 … T−1 of one trace:
  rvis_cos[layer]   DSTP's RVIS score, unpruned: cosine between the step's attention over the visual tokens and
                    the prefill anchor's (step 0 is the anchor itself, so it is 1)
  key_mass[layer]   the step's attention mass on the image (E013: `probe.mass_on: image`), from unmasked logits
  entropy           the entropy (nats) of the step's next-token distribution
Signals are named `rvis_cos/<layer>`, `key_mass/<layer>` and `entropy`.

Everything here is plain numpy, so it runs on the laptop and in the tests without a model.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Series = Dict[str, np.ndarray]


def signals_of(record: Dict[str, Any], wanted: Iterable[str]) -> Series:
    """The wanted signals present in one step record, as float arrays (missing ones are left out)."""
    out: Series = {}
    for name in wanted:
        kind, _, layer = name.partition("/")
        v = record.get(kind)
        if isinstance(v, dict):
            v = v.get(layer)
        elif layer:
            v = None
        if v:
            out[name] = np.asarray(v, dtype=float)
    return out


def dstp_triggers(scores: Sequence[float], tau: float, window: int, first: int = 1) -> List[int]:
    """The steps at which DSTP's trigger would fire on this score series (masking.DSTP's schedule).

    Detection runs at decode steps from `first` on (step 0 is the anchor) while no window is open. A score
    below `tau` fires a trigger and opens a window of `window` steps (the trigger step included), during which
    detection is skipped; detection resumes `window` + 1 steps after the trigger."""
    trig: List[int] = []
    remain = 0
    for s in range(first, len(scores)):
        if remain == 0:
            if scores[s] < tau:
                trig.append(s)
                remain = window
        else:
            remain -= 1
    return trig


def window_mean(x: np.ndarray, a: int, b: int) -> Optional[float]:
    """Mean of x[a:b], or None if the window is empty or not wholly inside x."""
    if a < 0 or b > len(x) or b <= a:
        return None
    return float(x[a:b].mean())


def profile(x: np.ndarray, t: int, span: int, bin_: int) -> List[Optional[float]]:
    """Means of x in bins of `bin_` steps from t − span to t + span (2·span/bin_ bins); None where a bin is not
    wholly inside the trace. Bin k covers [t − span + k·bin_, t − span + (k+1)·bin_)."""
    starts = range(t - span, t + span, bin_)
    vals = [window_mean(x, a, a + bin_) for a in starts]
    return [None if v is None else round(v, 5) for v in vals]


def _r6(v: Optional[float]) -> Optional[float]:
    """Stored means keep 6 decimals (the logged signals have 5), so the files `./ck report` sends stay small."""
    return None if v is None else round(v, 6)


def count_in(steps: Sequence[int], a: int, b: int) -> int:
    return sum(1 for s in steps if a <= s < b)


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """P(a random pos > a random neg), ties counted half (the Mann–Whitney AUC). NaN if either side is empty."""
    p, n = np.asarray(pos, dtype=float), np.sort(np.asarray(neg, dtype=float))
    if p.size == 0 or n.size == 0:
        return float("nan")
    lo = np.searchsorted(n, p, side="left")
    hi = np.searchsorted(n, p, side="right")
    return float((lo + 0.5 * (hi - lo)).sum() / (p.size * n.size))


def cluster_bootstrap(clusters: Sequence[str], stat, n_boot: int = 2000, seed: int = 0,
                      alpha: float = 0.05) -> Tuple[float, float]:
    """Percentile CI of `stat(index_array)` when whole clusters (here: problems) are resampled with replacement.

    `clusters[i]` is the cluster of unit i; `stat` takes an integer array of unit indices (with repeats)."""
    ids = list(dict.fromkeys(clusters))
    members = {c: [] for c in ids}
    for i, c in enumerate(clusters):
        members[c].append(i)
    groups = [np.asarray(members[c]) for c in ids]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        v = stat(np.concatenate([groups[k] for k in pick]))
        if v == v:
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def trace_summary(sig: Series, T: int, tau: float, window: int, rvis: Iterable[str],
                  split: Optional[int] = None) -> Dict[str, Any]:
    """Per-trace levels (mean over decode steps 1 … T−1) and DSTP's simulated trigger rate on each RVIS signal.
    With `split` (a mask step), the levels are also given before and after it."""
    out: Dict[str, Any] = {"levels": {}, "dstp": {}}
    for name, x in sig.items():
        n = min(T, len(x))
        out["levels"][name] = _r6(window_mean(x, 1, n))
        if split is not None:
            out.setdefault("levels_before_mask", {})[name] = _r6(window_mean(x, 1, min(split, n)))
            out.setdefault("levels_after_mask", {})[name] = _r6(window_mean(x, split, n))
    for name in rvis:
        x = sig.get(name)
        if x is None:
            continue
        n = min(T, len(x))
        trig = dstp_triggers(x[:n], tau, window)
        out["dstp"][name] = {"triggers": len(trig), "per_1000": _r6(1000 * len(trig) / max(1, n - 1)),
                             "below_tau_share": _r6(float((x[1:n] < tau).mean())) if n > 1 else None,
                             "first_trigger": trig[0] if trig else None}
    return out


def window_stats(sig: Series, T: int, t: int, w: int, tau: float, window: int, rvis: Iterable[str],
                 span: int, bin_: int) -> Dict[str, Dict[str, Any]]:
    """For each signal: the means over [t − w, t) (`before`) and [t, t + w) (`after`), and a profile around t.
    For each RVIS signal also DSTP's simulated triggers, and the share of steps below tau, in each window."""
    out: Dict[str, Dict[str, Any]] = {}
    rvis = set(rvis)
    for name, x in sig.items():
        x = x[:T]
        d: Dict[str, Any] = {"before": _r6(window_mean(x, t - w, t)), "after": _r6(window_mean(x, t, t + w)),
                             "profile": profile(x, t, span, bin_)}
        if name in rvis:
            trig = dstp_triggers(x, tau, window)
            d.update(trig_before=count_in(trig, t - w, t), trig_after=count_in(trig, t, t + w),
                     below_before=_r6(window_mean((x < tau).astype(float), max(1, t - w), t)),
                     below_after=_r6(window_mean((x < tau).astype(float), t, t + w)))
        out[name] = d
    return out
