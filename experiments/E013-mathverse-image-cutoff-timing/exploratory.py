"""E013, exploratory follow-ups (decided 2026-12-14, after the results; NOT pre-registered; they decide nothing).

Why: G14's noise flag is raised. The full rerun changes 13.3 % of G11's answers, above the pre-registered 5 %
threshold, so the late-mask change rates cannot be read against the thresholds alone. These comparisons pair
each condition with E013's own full rerun, on the same 83 problems:

  A. "changed vs G11" per problem, condition vs full rerun: discordant pairs and an exact McNemar test;
  B. "changed vs E013's full rerun" (same torch build and GPU; a capped trace on either side counts as changed);
  C. correctness per problem, condition vs full rerun: discordant pairs and an exact McNemar test.

Usage (from the repo root): python experiments/E013-mathverse-image-cutoff-timing/exploratory.py [runs_dir]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from cuekeep.eval.gate_analysis import load_rows, same_answer  # noqa: E402

CONDS = ["img-f0", "img-f25", "img-f50", "img-f75", "fastv33"]
TOL = 0.01                                                   # the pre-registered numeric tolerance


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main(runs: Path) -> str:
    rows = {c: {r["id"]: r for r in load_rows(runs / c)} for c in ["full", *CONDS]}
    ids = list(rows["full"])

    def changed_g11(r):
        return r["hit_cap"] or not same_answer(r["extracted_answer"], r.get("ref_answer"), TOL)

    full = rows["full"]
    md = ["# E013 exploratory follow-ups (not pre-registered; decide nothing)", "",
          f"n = {len(ids)} Vision Dominant problems; reference for A is G11's full answer, for B and C E013's own "
          "full rerun.", "",
          "| condition | A: changed vs G11 only here / only in full rerun / both (p) | B: changed vs E013 full % "
          "| C: accuracy % | C: full right & this wrong / reverse (p) |", "|---|---|---|---|---|"]
    for c in CONDS:
        r = rows[c]
        a1 = sum(changed_g11(r[i]) and not changed_g11(full[i]) for i in ids)
        a2 = sum(not changed_g11(r[i]) and changed_g11(full[i]) for i in ids)
        ab = sum(changed_g11(r[i]) and changed_g11(full[i]) for i in ids)
        b = sum(r[i]["hit_cap"] or full[i]["hit_cap"]
                or not same_answer(r[i]["extracted_answer"], full[i]["extracted_answer"], TOL) for i in ids)
        c1 = sum(full[i]["correct"] and not r[i]["correct"] for i in ids)
        c2 = sum(not full[i]["correct"] and r[i]["correct"] for i in ids)
        acc = sum(bool(r[i]["correct"]) for i in ids)
        md.append(f"| {c} | {a1} / {a2} / {ab} (p = {mcnemar_exact(a1, a2):.2g}) | {100 * b / len(ids):.1f} "
                  f"| {100 * acc / len(ids):.1f} | {c1} / {c2} (p = {mcnemar_exact(c1, c2):.2g}) |")
    acc_full = sum(bool(full[i]["correct"]) for i in ids)
    md += ["", f"Full rerun accuracy: {100 * acc_full / len(ids):.1f} %.",
           "B has no same-environment noise floor (there is one full rerun), so it cannot be read on its own."]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    runs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "runs" / "E013-mathverse-image-cutoff-timing"
    print(main(runs_dir))
