"""Audit of E024's curated runs and follow ups decided after the results. None of it was registered and
none of it changes gate G25.

    python experiments/E024-protect-the-opening-gate/exploratory.py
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

from cuekeep.eval.mathverse_scoring import rescore_rows

RESULTS = Path(__file__).resolve().parent / "results"
FULL = ROOT / "experiments/E013-mathverse-image-cutoff-timing/results/full/outputs.jsonl.gz"
CONDITIONS = ("sched256", "fastv-matched")
OPENING = 256


def rows_of(cond: str) -> dict:
    """The result rows of one condition, keyed by problem id."""
    lines = (RESULTS / cond / "results.jsonl").read_text().splitlines()
    return {r["id"]: r for r in map(json.loads, lines)}


def texts_of(path: Path) -> dict:
    """The full generated texts saved next to a run, keyed by problem id."""
    with gzip.open(path, "rt") as f:
        return {r["id"]: r["text"] for r in map(json.loads, f)}


def mcnemar(a: int, b: int) -> float:
    """The exact two sided McNemar p value for a discordant problems one way and b the other."""
    n = a + b
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def split(s: dict, f: dict, ids: list) -> tuple:
    """(problems only the schedule solves, problems only FastV solves) among the given ids."""
    gained = [i for i in ids if s[i]["correct"] and not f[i]["correct"]]
    lost = [i for i in ids if f[i]["correct"] and not s[i]["correct"]]
    return gained, lost


def main() -> None:
    """Print the audit and the follow ups as Markdown."""
    stored = {c: {i: bool(r["correct"]) for i, r in rows_of(c).items()} for c in CONDITIONS}
    rows = {c: {r["id"]: r for r in rescore_rows(RESULTS / c, list(rows_of(c).values()))} for c in CONDITIONS}
    s, f = rows["sched256"], rows["fastv-matched"]
    ids = list(s)
    gained, lost = split(s, f, ids)

    print("# E024: audit and exploratory follow-ups (decided after the results, none changes G25)\n")
    print("## Audit\n")
    print(f"- Same problems in the same order in both conditions: {ids == list(f)} ({len(ids)}).")
    for c in CONDITIONS:
        changed = [i for i in ids if bool(rows[c][i]["correct"]) != stored[c][i]]
        print(f"- {c}: {sum(bool(rows[c][i]['correct']) for i in ids)} correct under the current scorer, "
              f"{len(changed)} verdicts differ from the ones stored at run time{': ' + ', '.join(changed) if changed else ''}.")
    off = 0
    for r in s.values():
        t, keep = r["output_tokens"], r["kept_tokens"] / r["visual_tokens"]
        off += abs((min(t, OPENING) + keep * max(t - OPENING, 0)) / t - r["visible_visual_frac"]) > 0.01
    print(f"- sched256 rows whose visible share is not {OPENING} whole steps and then the kept share: {off}.")
    print(f"- Gained / lost: {len(gained)} / {len(lost)}, exact McNemar p {mcnemar(len(gained), len(lost)):.3g}.")

    print("\n## Is the gain only more finished traces?\n")
    print("The analysis row marked `finished` is the difference in the share of traces that finish, "
          "not accuracy among finished traces.\n")
    print("| | sched256 | fastv-matched |\n|---|---|---|")
    fin = {c: [i for i in ids if not rows[c][i]["hit_cap"]] for c in CONDITIONS}
    print(f"| finished traces | {len(fin['sched256'])} | {len(fin['fastv-matched'])} |")
    print("| correct among its own finished traces, % | " + " | ".join(
        f"{100 * sum(bool(rows[c][i]['correct']) for i in fin[c]) / len(fin[c]):.1f}" for c in CONDITIONS) + " |")
    both = [i for i in ids if not s[i]["hit_cap"] and not f[i]["hit_cap"]]
    g, l = split(s, f, both)
    print(f"\nOn the {len(both)} problems both finish, the schedule solves {sum(bool(s[i]['correct']) for i in both)} "
          f"and FastV {sum(bool(f[i]['correct']) for i in both)} ({len(g)} gained, {len(l)} lost, "
          f"McNemar p {mcnemar(len(g), len(l)):.3g}).")
    unfin = sum(f[i]["hit_cap"] for i in gained) - sum(s[i]["hit_cap"] for i in lost)
    print(f"Of the net {len(gained) - len(lost)} problems, {unfin} involve a trace that one side did not finish and "
          f"{len(gained) - len(lost) - unfin} are different answers from two finished traces.")
    print("Restricting to problems both finish selects on an outcome of the condition, so read it as a description.")

    print("\n## Visible budget counted per generated token\n")
    for c in CONDITIONS:
        v = list(rows[c].values())
        share = sum(r["visible_visual_frac"] * r["output_tokens"] for r in v) / sum(r["output_tokens"] for r in v)
        mean = sum(r["visible_visual_frac"] for r in v) / len(v)
        print(f"- {c}: {share:.3f} per token, {mean:.3f} as the registered mean over problems.")

    print("\n## The opening against E013's full image run\n")
    full = texts_of(FULL)
    for c in CONDITIONS:
        out = texts_of(RESULTS / c / "outputs.jsonl.gz")
        pre = [len(os.path.commonprefix([out[i], full[i]])) for i in ids if i in full]
        print(f"- {c}: {len(pre)} problems in common, median shared opening {statistics.median(pre):.0f} characters.")


if __name__ == "__main__":
    main()
