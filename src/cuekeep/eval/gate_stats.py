"""Small sample statistics for paired comparisons between two conditions (numpy only).

wilson         95 % Wilson score interval for a proportion
mcnemar_exact  two sided exact McNemar p value from the two disagreement counts
paired_diff    mean of x - y over paired units, with a percentile bootstrap confidence interval

All gate comparisons are paired by item id (by pair id in G12). The bootstrap resamples whole items, so each
item always contributes its result under both conditions."""
from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np

Z95 = 1.959963984540054


# Token caps at which accuracy and the visible image share are reported.
TOKEN_CAPS = (1024, 2048, 4096, 8192, 16384)

def wilson(k: int, n: int, z: float = Z95) -> Tuple[float, float]:
    """The Wilson score interval for k successes in n trials."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p for b vs c discordant pairs (b: only A right, c: only B right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_diff(x: Sequence[float], y: Sequence[float], n_boot: int = 10000, seed: int = 0,
                alpha: float = 0.05) -> Dict[str, float]:
    """The mean of x - y with a bootstrap confidence interval. x[i] and y[i] belong to the same item."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.shape != ya.shape or xa.ndim != 1:
        raise ValueError("x and y must be 1-D and the same length (one value per paired unit)")
    n = xa.size
    if n == 0:
        return {"n": 0, "diff": float("nan"), "lo": float("nan"), "hi": float("nan")}
    d = xa - ya
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"n": int(n), "diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}


def discordant(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, float]:
    """Counts for paired booleans: only_a (A right, B wrong), only_b, and the exact McNemar p."""
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    return {"only_a": only_a, "only_b": only_b, "mcnemar_p": mcnemar_exact(only_a, only_b)}


def fmt_pct(p: float) -> str:
    return "n/a" if p != p else f"{100 * p:.1f}"


def fmt_ci(lo: float, hi: float) -> str:
    return "n/a" if lo != lo else f"[{100 * lo:.1f}, {100 * hi:.1f}]"
