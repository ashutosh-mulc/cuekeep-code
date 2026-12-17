"""Per-pass summaries of teacher-forced KL, and the ratio statistics of G16 (E015). numpy only.

A pass compares a masked teacher-forced pass with the unmasked one on the same trace, step by step: kl[s] is
KL(p_unmasked ‖ p_masked) at decode step s, and dlogp[s] the change in log-probability of the trace's own token s.
Steps follow masking.py: step s predicts generated token s; the trace has T steps; `think_end` is the index of
</think>, so the answer tokens are steps think_end+1 … T−1.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

SEGMENT_EDGES = (0, 64, 256, 1024)        # thinking segments [0, 64), [64, 256), [256, 1024), [1024, think end)


def segments(end: int) -> Dict[str, tuple]:
    """The thinking segments under their fixed names: "0-64", "64-256", "256-1024", "1024-end". A trace whose
    thinking ends earlier fills only the segments that start before its end, each up to that end."""
    e = list(SEGMENT_EDGES)
    out = {f"{a}-{b}": (a, b) for a, b in zip(e[:-1], e[1:])}
    out[f"{e[-1]}-end"] = (e[-1], max(end, e[-1]))
    return out


def _sig(x: Optional[float], digits: int = 5) -> Optional[float]:
    """Round to `digits` significant digits (rows stay small); None and non-finite values pass as None."""
    if x is None or not np.isfinite(x):
        return None
    return float(f"{x:.{digits}g}")


def _mean(x: np.ndarray, a: int, b: int) -> Optional[float]:
    a, b = max(0, a), min(len(x), b)
    return float(x[a:b].mean()) if b > a else None


def summarise_pass(kl: Sequence[float], dlogp: Sequence[float], think_end: Optional[int], finished: bool,
                   t: int = 0, local: int = 128) -> Dict[str, Any]:
    """What one pass changed, as a few numbers.

    kl_all          mean KL over every step
    kl_after        mean KL over steps [t, T)                 (the mask's own steps)
    kl_think_after  mean KL over thinking steps [t, think_end) (all of [t, T) when thinking never closed)
    kl_local        mean KL over [t, t + local)
    kl_seg          mean KL per thinking segment (`segments`: [0,64), [64,256), [256,1024), [1024, think end),
                    each cut at the end of thinking)
    kl_ans          mean KL over the answer steps (finished traces with a closed </think> only)
    dlogp_ans       summed change in log-probability of the trace's own answer tokens (negative: less likely)
    """
    kl, dlogp = np.asarray(kl, dtype=float), np.asarray(dlogp, dtype=float)
    T = len(kl)
    if len(dlogp) != T:
        raise ValueError("kl and dlogp must have one value per step")
    end = think_end if think_end is not None else T
    ans = finished and think_end is not None and think_end + 1 < T
    seg = {name: _sig(_mean(kl, a, min(b, end))) for name, (a, b) in segments(end).items() if a < end}
    return {
        "kl_all": _sig(float(kl.mean())) if T else None,
        "kl_after": _sig(_mean(kl, t, T)),
        "kl_think_after": _sig(_mean(kl, t, end)),
        "kl_local": _sig(_mean(kl, t, t + local)),
        "kl_seg": seg,
        "kl_ans": _sig(_mean(kl, think_end + 1, T)) if ans else None,
        "dlogp_ans": _sig(float(dlogp[think_end + 1:].sum())) if ans else None,
        "n_ans": (T - think_end - 1) if ans else 0,
    }


def means_from(kl: Sequence[float], starts: Sequence[int], think_end: Optional[int]) -> Dict[str, Optional[float]]:
    """{str(t): mean KL over thinking steps [t, think end)} for each grid step t inside thinking (think end = T when
    thinking never closed). Stored for the passes that hide from step 0 and for the null pass: G16 compares hiding
    from t with never seeing the image *on the same steps*, and the round-off floor on those steps."""
    kl = np.asarray(kl, dtype=float)
    end = think_end if think_end is not None else len(kl)
    return {str(int(t)): _sig(_mean(kl, int(t), end)) for t in starts if int(t) < end}


def binned(x: Sequence[float], bin_: int) -> List[Optional[float]]:
    """Means over consecutive bins of `bin_` steps (the last bin may be shorter): the stored KL profile."""
    x = np.asarray(x, dtype=float)
    return [_sig(float(x[a:a + bin_].mean()), 4) for a in range(0, len(x), bin_)]


def ratio_of_sums(num: np.ndarray, den: np.ndarray, idx: Optional[np.ndarray] = None) -> float:
    """Σ num / Σ den over the units in `idx` (all by default); nan when Σ den is 0."""
    if idx is not None:
        num, den = num[idx], den[idx]
    d = float(np.sum(den))
    return float(np.sum(num)) / d if d > 0 else float("nan")


def repair(kl_c: np.ndarray, kl_base: np.ndarray, idx: Optional[np.ndarray] = None) -> float:
    """1 − Σ KL(condition) / Σ KL(baseline): the share of the baseline's departure from the full model that the
    condition removes (1: back to the full model; 0: no better than the baseline; < 0: worse)."""
    return 1.0 - ratio_of_sums(kl_c, kl_base, idx)


def time_verdict(r: Dict[int, float], early_by: int, gradual_by: int, max_ratio: float) -> str:
    """G16 A1: the first grid step t at which hiding the image from t on keeps at most `max_ratio` of the
    from-0 effect on the answer. early: by `early_by`; gradual: by `gradual_by`; late: not by then;
    incomplete: no usable ratio at or before `gradual_by`."""
    usable = {t: v for t, v in r.items() if v == v and t <= gradual_by}
    if not usable:
        return "incomplete"
    hit = [t for t in sorted(usable) if usable[t] <= max_ratio]
    if hit and hit[0] <= early_by:
        return "early"
    if hit:
        return "gradual"
    return "late"


def band_verdict(delta: float, ci: Sequence[float], margin: float) -> str:
    """A paired difference against a margin: `above` (≥ margin, CI above 0), `below` (≤ −margin, CI below 0),
    `same` (|Δ| < margin), otherwise `unclear`. nan: `incomplete`."""
    if delta != delta:
        return "incomplete"
    lo, hi = ci
    if delta >= margin and lo > 0:
        return "above"
    if delta <= -margin and hi < 0:
        return "below"
    if abs(delta) < margin:
        return "same"
    return "unclear"
