"""E013, exploratory follow-ups (decided 2026-12-14, after the results, NOT pre-registered, they decide nothing).

Why: G14's noise flag is raised. The full rerun changes 13.3 % of G11's answers, above the pre-registered 5 %
threshold, so the change rates of the late masks cannot be read against the thresholds alone. These comparisons
pair each condition with E013's own full rerun, on the same 83 problems:

  A. "changed vs G11" per problem, condition against full rerun: discordant pairs and an exact McNemar test.
  B. "changed vs E013's full rerun" (same torch build and GPU, a capped trace on either side counts as changed).
  C. Correctness per problem, condition against full rerun: discordant pairs and an exact McNemar test.

Added 2026-12-15, when the full texts (outputs.jsonl.gz) arrived with `./ck report E013`:

  D. Reproducibility in the same environment. Before its mask step t, a condition with a late mask runs exactly
     the code of `full` (RegionMask hides nothing, so every attention call goes to the model's own kernel), on
     the same inputs, greedily. So two conditions should produce the same tokens up to the earlier of their mask
     steps. D counts the problems whose traces split before that step, for each pair, from the retokenized texts
     (the token ids stay on the server). Retokenizing a decoded text need not give back the generated ids, so D
     also reports how many retokenized traces have the generated length (`output_tokens`, less the end of
     sequence token that decoding drops from a finished trace), and counts the splits again with a margin: at
     least MARGIN tokens before t, so that a split step off by a few tokens cannot move a split from after the
     mask to before it. It also lists the problems where a late mask never fired (the trace ended before t).
     Those are pure reruns of `full`.
     (Corrected 2026-12-15 after a code review. This said the split step was "exact to within a token", which
     retokenizing does not guarantee. The length check and the margin column replace that claim.)

Usage (from the repo root): python experiments/E013-mathverse-image-cutoff-timing/exploratory.py [runs_dir]
D needs each condition's outputs.jsonl.gz and the Qwen3-VL tokenizer (Hugging Face cache). It is skipped otherwise."""
from __future__ import annotations

import gzip
import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from cuekeep.eval.gate_analysis import load_rows, same_answer  # noqa: E402

CONDS = ["img-f0", "img-f25", "img-f50", "img-f75", "fastv33"]
LATE = ["img-f25", "img-f50", "img-f75"]
TOL = 0.01                                                   # the pre-registered numeric tolerance
MODEL_ID = "Qwen/Qwen3-VL-4B-Thinking"
MARGIN = 20               # D: a split counted again only if it falls at least this many tokens before t


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main(runs: Path) -> str:
    """Build the exploratory report from E013's run folders."""
    rows = {c: {r["id"]: r for r in load_rows(runs / c)} for c in ["full", *CONDS]}
    assert all(set(rows[c]) == set(rows["full"]) for c in CONDS), "conditions must cover the same problems"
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
           "B has no same-environment noise floor (there is one full rerun), so it cannot be read on its own; "
           "D shows that one exists."]
    return "\n".join(md) + "\n" + reproducibility(runs, rows)


def lcp(a: list, b: list) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def reproducibility(runs: Path, rows: dict) -> str:
    """D: do conditions that run identical code reproduce each other's tokens before their mask steps?"""
    conds = ["full", *LATE]
    if not all((runs / c / "outputs.jsonl.gz").exists() for c in conds):
        return "\nD skipped: the conditions' outputs.jsonl.gz are not here.\n"
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
    except Exception as e:                                   # no cache and no network
        return f"\nD skipped: no tokenizer ({type(e).__name__}).\n"
    ids_of = {}
    same_len = total = 0
    for c in conds:
        with gzip.open(runs / c / "outputs.jsonl.gz", "rt") as f:
            ids_of[c] = {o["id"]: tok.encode(o["text"], add_special_tokens=False) for o in map(json.loads, f)}
        for i, ids in ids_of[c].items():
            total += 1
            r = rows[c][i]
            same_len += len(ids) == r["output_tokens"] - (0 if r["hit_cap"] else 1)   # decoding drops the end token

    def t(c, i):
        return rows[c][i].get("mask_from_step", math.inf) if c in rows else math.inf

    keys = list(rows["full"])
    md = ["", "## D. Same-environment reproducibility (from the texts)", "",
          "Pairs that run identical code on identical inputs, greedily, until the earlier mask step t. "
          "\"Split before t\": the two traces already differ before either mask fired.",
          f"Retokenized traces with the generated length (less the end token a finished trace drops): {same_len} of "
          f"{total}.", "",
          f"| pair | n | split before t | split ≥ {MARGIN} tokens before t | median split step | median t |",
          "|---|---|---|---|---|---|"]
    for a_i, a in enumerate(conds):
        for b in conds[a_i + 1:]:
            splits, ts, early = [], [], 0
            for i in keys:
                tm = min(t(a, i), t(b, i))
                L = lcp(ids_of[a][i], ids_of[b][i])
                ts.append(tm)
                if L < tm - 1 and L < min(len(ids_of[a][i]), len(ids_of[b][i])):
                    splits.append(L)
                    early += L <= tm - MARGIN
            med = f"{statistics.median(splits):.0f}" if splits else "-"
            md.append(f"| {a} vs {b} | {len(keys)} | {len(splits)} ({100 * len(splits) / len(keys):.0f} %) "
                      f"| {early} ({100 * early / len(keys):.0f} %) | {med} "
                      f"| {statistics.median(ts):.0f} |")
    full = rows["full"]
    never = [(c, r) for c in LATE for r in rows[c].values() if r["output_tokens"] <= r["mask_from_step"]]
    diff = [(c, r) for c, r in never if r["hit_cap"] or full[r["id"]]["hit_cap"]
            or not same_answer(r["extracted_answer"], full[r["id"]]["extracted_answer"], TOL)]
    md += ["", f"Late masks that never fired (trace ended before t, so a pure rerun of full): {len(never)} runs on "
           f"{len({r['id'] for _, r in never})} problems; the answer differs from full in {len(diff)}"
           + (" (" + ", ".join(f"{c} {r['id']}" for c, r in diff) + ")" if diff else "") + ". "
           "These are short traces, so they say little about the floor on long ones."]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    runs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "runs" / "E013-mathverse-image-cutoff-timing"
    print(main(runs_dir))
