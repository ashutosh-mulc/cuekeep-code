"""Signals read from the per step logs (steps.jsonl.gz), for the DSTP detector gate G15 (E014).

For each decode step of a trace the runner logs:
    rvis_cos[layer]   cosine between the step's attention over the image tokens and step 0's (DSTP's score
                      without pruning, so step 0 is 1)
    key_mass[layer]   the share of the step's attention on the image, computed without any mask
    entropy           entropy of the step's next token distribution, in nats
Signals are named rvis_cos/<layer>, key_mass/<layer> and entropy. Everything here is plain numpy and runs
without a model."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

Series = dict[str, np.ndarray]


def signals_of(record: dict[str, Any], wanted: Iterable[str]) -> Series:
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


def dstp_triggers(scores: Sequence[float], tau: float, window: int, first: int = 1) -> list[int]:
    """The steps at which DSTP's trigger would fire on a series of scores, following the schedule in masking.DSTP.

    Detection runs from step `first` while no window is open. A score below tau fires and opens a window of
    `window` steps. Detection resumes `window` + 1 steps after the trigger."""
    trig: list[int] = []
    remain = 0
    for s in range(first, len(scores)):
        if remain == 0:
            if scores[s] < tau:
                trig.append(s)
                remain = window
        else:
            remain -= 1
    return trig


def window_mean(x: np.ndarray, a: int, b: int) -> float | None:
    """Mean of x[a:b], or None if the window is empty or not wholly inside x."""
    if a < 0 or b > len(x) or b <= a:
        return None
    return float(x[a:b].mean())


def profile(x: np.ndarray, t: int, span: int, bin_: int) -> list[float | None]:
    """The mean of x in bins of `bin_` steps from `span` steps before t to `span` steps after it. A bin that is not
    fully inside the trace is None."""
    starts = range(t - span, t + span, bin_)
    vals = [window_mean(x, a, a + bin_) for a in starts]
    return [None if v is None else round(v, 5) for v in vals]


def _r6(v: float | None) -> float | None:
    """Stored means keep 6 decimals (the logged signals have 5), so the files `./ck report` sends stay small."""
    return None if v is None else round(v, 6)


def count_in(steps: Sequence[int], a: int, b: int) -> int:
    return sum(1 for s in steps if a <= s < b)


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """The chance that a random positive scores higher than a random negative, ties counting half (the area under
    the ROC curve). NaN if either group is empty."""
    p, n = np.asarray(pos, dtype=float), np.sort(np.asarray(neg, dtype=float))
    if p.size == 0 or n.size == 0:
        return float("nan")
    lo = np.searchsorted(n, p, side="left")
    hi = np.searchsorted(n, p, side="right")
    return float((lo + 0.5 * (hi - lo)).sum() / (p.size * n.size))


def cluster_bootstrap(
    clusters: Sequence[str], stat, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Bootstrap confidence interval that resamples whole problems, not single units.

    clusters[i] is the problem of unit i. `stat` takes an array of unit indices, which may repeat."""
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


def trace_summary(
    sig: Series, T: int, tau: float, window: int, rvis: Iterable[str], split: int | None = None
) -> dict[str, Any]:
    """The average of each signal over a trace (step 0 excluded) and how often DSTP's trigger would fire. With
    `split` (a mask step) the averages are also given before and after it."""
    out: dict[str, Any] = {"levels": {}, "dstp": {}}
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
        out["dstp"][name] = {
            "triggers": len(trig),
            "per_1000": _r6(1000 * len(trig) / max(1, n - 1)),
            "below_tau_share": _r6(float((x[1:n] < tau).mean())) if n > 1 else None,
            "first_trigger": trig[0] if trig else None,
        }
    return out


def window_stats(
    sig: Series, T: int, t: int, w: int, tau: float, window: int, rvis: Iterable[str], span: int, bin_: int
) -> dict[str, dict[str, Any]]:
    """For each signal: its mean in the w steps before t and in the w steps from t on, and its profile around t.
    For attention similarity signals it also reports the DSTP triggers and the share of steps below tau."""
    out: dict[str, dict[str, Any]] = {}
    rvis = set(rvis)
    for name, x in sig.items():
        x = x[:T]
        d: dict[str, Any] = {
            "before": _r6(window_mean(x, t - w, t)),
            "after": _r6(window_mean(x, t, t + w)),
            "profile": profile(x, t, span, bin_),
        }
        if name in rvis:
            trig = dstp_triggers(x, tau, window)
            d.update(
                trig_before=count_in(trig, t - w, t),
                trig_after=count_in(trig, t, t + w),
                below_before=_r6(window_mean((x < tau).astype(float), max(1, t - w), t)),
                below_after=_r6(window_mean((x < tau).astype(float), t, t + w)),
            )
        out[name] = d
    return out
