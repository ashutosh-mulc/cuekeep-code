"""Audit of E026's curated runs and follow ups decided after the results. None of it was registered and
none of it changes gate G27.

    python experiments/E026-second-model-8b/exploratory.py
"""
from __future__ import annotations

import gzip
import json
import math
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cuekeep.eval.mathverse_scoring import rescore_rows  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
DEV = ROOT / "experiments/E024-protect-the-opening-gate/results/sched256/results.jsonl"
CONDITIONS = ("full", "fastv33", "fastv-matched", "sched256", "img-0")
PAIRS = (("full", "fastv33"), ("full", "img-0"), ("full", "fastv-matched"), ("sched256", "fastv-matched"),
         ("sched256", "fastv33"), ("full", "sched256"))
OPENING = 256


def rows_of(path: Path) -> dict:
    """The result rows of one run, keyed by problem id."""
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def texts_of(cond: str) -> dict:
    """The full generated texts saved next to a run, keyed by problem id."""
    with gzip.open(RESULTS / cond / "outputs.jsonl.gz", "rt") as f:
        return {r["id"]: r["text"] for r in map(json.loads, f)}


def mcnemar(a: int, b: int) -> float:
    """The exact two sided McNemar p value for a discordant problems one way and b the other."""
    n = a + b
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def split(x: dict, y: dict, ids: list) -> tuple:
    """(problems only x solves, problems only y solves) among the given ids."""
    return ([i for i in ids if x[i]["correct"] and not y[i]["correct"]],
            [i for i in ids if y[i]["correct"] and not x[i]["correct"]])


def share_ok(cond: str, r: dict) -> bool:
    """Whether a row shows the image share its condition should give."""
    t, v = r["output_tokens"], r["visible_visual_frac"]
    if cond == "full":
        return v > 0.999
    if cond == "img-0":
        return v < 0.01
    keep = r["kept_tokens"] / r["visual_tokens"]
    want = (min(t, OPENING) + keep * max(t - OPENING, 0)) / t if cond == "sched256" else keep
    return abs(want - v) <= 0.01


def main() -> None:
    """Print the audit and the follow ups as Markdown."""
    raw = {c: rows_of(RESULTS / c / "results.jsonl") for c in CONDITIONS}
    stored = {c: {i: bool(r["correct"]) for i, r in raw[c].items()} for c in CONDITIONS}
    rows = {c: {r["id"]: r for r in rescore_rows(RESULTS / c, list(raw[c].values()))} for c in CONDITIONS}
    ids = list(rows["full"])

    print("# E026: audit and exploratory follow-ups (decided after the results, none changes G27)\n")
    print("## Audit\n")
    print(f"- Same problems in all five conditions: {all(set(rows[c]) == set(ids) for c in CONDITIONS)} ({len(ids)}).")
    print(f"- Problems shared with E024's dev set: {len(set(ids) & set(rows_of(DEV)))}.")
    for c in CONDITIONS:
        v = rows[c]
        changed = sum(bool(v[i]["correct"]) != stored[c][i] for i in ids)
        off = sum(not share_ok(c, v[i]) for i in ids)
        print(f"- {c}: {sum(bool(v[i]['correct']) for i in ids)} correct under the current scorer, {changed} verdicts "
              f"differ from run time, {off} rows with an unexpected image share.")

    print("\n## Paired comparisons, and how much is only finishing\n")
    print("The analysis rows marked `finished` are differences in the share of traces that finish, not accuracy "
          "among finished traces. The last two columns use only problems that both sides finish.\n")
    print("| a − b | net problems, all | p | net from an unfinished trace | both finish: n, a vs b correct | p |")
    print("|---|---|---|---|---|---|")
    for a, b in PAIRS:
        x, y = rows[a], rows[b]
        g, l = split(x, y, ids)
        unfin = sum(y[i]["hit_cap"] for i in g) - sum(x[i]["hit_cap"] for i in l)
        both = [i for i in ids if not x[i]["hit_cap"] and not y[i]["hit_cap"]]
        bg, bl = split(x, y, both)
        print(f"| {a} − {b} | {len(g) - len(l):+d} ({len(g)} / {len(l)}) | {mcnemar(len(g), len(l)):.3g} | {unfin:+d} "
              f"| {len(both)}: {sum(bool(x[i]['correct']) for i in both)} vs {sum(bool(y[i]['correct']) for i in both)} "
              f"| {mcnemar(len(bg), len(bl)):.3g} |")
    print("\nRestricting to problems both finish selects on an outcome of the condition, so read it as a description.")

    print("\n## Visible budget counted per generated token\n")
    for c in ("sched256", "fastv-matched"):
        v = list(rows[c].values())
        share = sum(r["visible_visual_frac"] * r["output_tokens"] for r in v) / sum(r["output_tokens"] for r in v)
        print(f"- {c}: {share:.3f} per token, {sum(r['visible_visual_frac'] for r in v) / len(v):.3f} as the mean "
              "over problems.")

    print("\n## Shared opening with the full run\n")
    full = texts_of("full")
    for c in ("sched256", "fastv-matched", "fastv33"):
        out = texts_of(c)
        pre = [len(os.path.commonprefix([out[i], full[i]])) for i in ids]
        print(f"- {c}: median {statistics.median(pre):.0f} characters.")


if __name__ == "__main__":
    main()
