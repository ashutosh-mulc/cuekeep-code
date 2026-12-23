#!/usr/bin/env python
"""Audit the curated results of a "where vs what" gate (E016 to E020) on the laptop. It decides nothing.

    python scripts/audit_wherewhat.py E016 E017      # writes experiments/<E###-...>/results/audit.md for each

It reads every condition folder in experiments/<E###-...>/results/ (results.jsonl and outputs.jsonl.gz, copied
from runs/ when the run arrived) and checks three things.

1. Rescoring. Every item is scored again from its raw output with the committed scorer
   (cuekeep.eval.wherewhat_scoring.score_wherewhat) and compared with the stored score, parsed flag, correctness,
   IoU (RefCOCO) and answer text (the runner stores its first 300 characters). The server changes files locally
   and those changes never reach the repo, so this is how a different scorer there would show up.
2. Run integrity. Commit, local changes, attempts and status from meta.json. 100 distinct items, with the same
   ids in the same order in every condition of a dataset. Masked calls per generated token (the number of layers
   masked at each step) and the visible share of image tokens, for each condition.
3. Sensitivity of ChartQA to answer format. The pre-registered metric is pix2struct's relaxed accuracy. It marks
   some answers wrong for their format alone, so each ChartQA condition is also read with five lenient rules,
   applied in this order to the items the official metric marks wrong:
     percent sign        a gold that is a bare number, answered with "%" (the official metric reads "56.6%" as 0.566)
     trailing period     the extraction drops a final "." and so turns "U.S." into "U.S"
     unevaluated expr.   "62/29" or "35283-8254=27029" (the value is evaluated, or the number after "=" is read)
     parenthetical gold  "Democrat (scores 60 to 100)" answered "Democrat"
     list gold           "[42.47, 54.91]" answered "42.47%, 54.91%" (every element present)
   Gold answers that are years are counted as well. Relaxed accuracy reads a year as a number, so any year within
   5 % (about 100 years either side of 2000) counts as correct. The lenient reading is a sensitivity analysis for
   the paper and never an input to a gate. Gates are decided on the pre-registered metric."""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cuekeep.eval.wherewhat_scoring import (  # noqa: E402
    _to_float, answer_text, needs_rescoring, relaxed_correct, score_wherewhat, short_answer)

PRED_CHARS = 300  # the runner stores the first 300 characters of the answer (conditions/runner.py)
_YEAR = re.compile(r"(19|20)\d\d")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?%?")


# ----------------------------------------------------------------------------- ChartQA, lenient reading

def _close(value: Optional[float], gold: Optional[float], tol: float = 0.05) -> bool:
    return value is not None and gold not in (None, 0) and abs(value - gold) / abs(gold) <= tol


def chartqa_lenient_rule(gold: str, answer: str) -> Optional[str]:
    """The first lenient rule under which `answer` (the text after </think>) matches `gold`, else None.

    Call it only for items the official metric marks wrong: it does not repeat the official comparison."""
    g = str(gold).strip()
    pred = short_answer(answer)
    flat = pred.replace(",", "").replace("$", "").strip()
    g_num = _to_float(g)
    if g_num is not None and not g.endswith("%"):
        nums = _NUMBER.findall(flat)
        if len(nums) == 1 and nums[0].endswith("%") and _close(_to_float(nums[0][:-1]), g_num):
            return "percent sign"
    if (pred + ".").lower() == g.lower():
        return "trailing period"
    if g_num is not None:
        m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", flat)
        if m and float(m.group(2)) != 0 and _close(float(m.group(1)) / float(m.group(2)), g_num):
            return "unevaluated expr."
        m = re.search(r"=\s*(-?\d+(?:\.\d+)?)\s*$", flat)
        if m and _close(float(m.group(1)), g_num):
            return "unevaluated expr."
    m = re.fullmatch(r"(.+?)\s*\(.*\)", g)
    if m and pred.strip().lower() == m.group(1).strip().lower():
        return "parenthetical gold"
    if g.startswith("[") and g.endswith("]"):
        parts = [p.strip() for p in g[1:-1].split(",") if p.strip()]
        pred_nums = [_to_float(n.rstrip("%")) for n in _NUMBER.findall(flat)]
        def present(p: str) -> bool:  # exact: with 5 % tolerance "2015" would match both 2015 and 2016
            v = _to_float(p)
            if v is not None:
                return any(x is not None and abs(x - v) < 1e-9 for x in pred_nums)
            return p.lower() in pred.lower()
        if len(parts) > 1 and all(present(p) for p in parts):
            return "list gold"
    return None


# ----------------------------------------------------------------------------- loading

def find_experiment(eid: str) -> Path:
    hits = sorted(p for p in (REPO / "experiments").glob(f"{eid}-*") if p.is_dir())
    if not hits:
        sys.exit(f"[audit] no experiments/{eid}-* folder")
    return hits[0]


def load_rows(d: Path) -> List[dict]:
    return [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines() if l.strip()]


def load_texts(d: Path) -> Optional[Dict[str, str]]:
    p = d / "outputs.jsonl.gz"
    if not p.exists():
        return None
    with gzip.open(p, "rt") as f:
        return {o["id"]: o["text"] for o in (json.loads(l) for l in f if l.strip())}


def item_of(r: dict) -> dict:
    """The scorer's view of an item, rebuilt from a stored row."""
    item = {"row_extra": {"dataset": r["dataset"]}, "answer": r["gold"],
            "answer_whole": r.get("model_key") == "instruct"}
    if r["dataset"] == "refcoco":
        g, rel = r["gold"], r["gt_box_rel"]  # pixels (xyxy) and the same box on Qwen's 0-1000 scale
        item["meta"] = {"img_size": [round(g[2] * 1000 / rel[2]), round(g[3] * 1000 / rel[3])]}
    return item


# ----------------------------------------------------------------------------- the three checks

def rescore(rows: List[dict], texts: Dict[str, str]) -> List[str]:
    """The rows whose stored scoring differs from what the committed scorer gives. Empty if all agree. A row scored by an
    older scorer version, for a dataset whose scoring has changed since (wherewhat_scoring.LAST_CHANGE), is expected
    to differ. It is skipped here and the gate analyses score it again (`expected_changes` counts them)."""
    bad = []
    for r in rows:
        if needs_rescoring(r):
            continue
        item = item_of(r)
        s = score_wherewhat(item, texts[r["id"]])
        diff = []
        if abs(s["score"] - r["score"]) > 1e-6:
            diff.append(f"score {r['score']} -> {s['score']}")
        if s["parsed"] != r["parsed"]:
            diff.append(f"parsed {r['parsed']} -> {s['parsed']}")
        if bool(s["correct"]) != bool(r["correct"]):
            diff.append(f"correct {r['correct']} -> {s['correct']}")
        if r["dataset"] == "refcoco" and s["parsed"] and abs(s["iou"] - r["iou"]) > 2e-3:
            diff.append(f"iou {r['iou']} -> {s['iou']}")
        ans = answer_text(texts[r["id"]], item["answer_whole"]) or ""
        if ans.strip()[:PRED_CHARS].strip() != (r.get("prediction") or "").strip():
            diff.append("answer text")
        if diff:
            bad.append(f"{r['id']}: " + ", ".join(diff))
    return bad


def mask_summary(rows: List[dict]) -> str:
    per_step = Counter()
    for r in rows:
        mc, n = r.get("masked_calls", 0) or 0, r.get("output_tokens", 0) or 0
        per_step[(mc // n if mc % n == 0 else round(mc / n, 2)) if n else ("n/a" if mc else 0)] += 1
    return ", ".join(f"{k} x{v}" if len(per_step) > 1 else f"{k}" for k, v in sorted(per_step.items(), key=str))


def audit(exp: Path) -> str:
    """The audit report of one experiment's curated results."""
    res = exp / "results"
    conds = sorted(d for d in res.iterdir() if d.is_dir() and (d / "results.jsonl").exists())
    md = [f"# {exp.name}: audit of the curated results (laptop; decides nothing)", "",
          "Written by `python scripts/audit_wherewhat.py`. See that script's docstring for what each check does.", ""]
    rows_of = {d.name: load_rows(d) for d in conds}

    md += ["## 1. Rescoring from the raw outputs with the committed scorer", "",
           "| condition | items | differ from stored | first differences |", "|---|---|---|---|"]
    n_all = n_bad = 0
    for d in conds:
        texts = load_texts(d)
        rows = rows_of[d.name]
        if texts is None:
            md.append(f"| {d.name} | {len(rows)} | not checked (no outputs.jsonl.gz) | |")
            continue
        missing = [r["id"] for r in rows if r["id"] not in texts]
        bad = rescore([r for r in rows if r["id"] in texts], texts) + [f"{i}: no raw output" for i in missing]
        n_all, n_bad = n_all + len(rows), n_bad + len(bad)
        md.append(f"| {d.name} | {len(rows)} | {len(bad)} | {'; '.join(bad[:3])} |")
    n_old = sum(needs_rescoring(r) for rows in rows_of.values() for r in rows)
    md += ["", f"{n_all - n_old - n_bad} of {n_all - n_old} compared items agree with the committed scorer"
           + (f". {n_old} rows were scored by an older scorer version whose rules have changed since, so they are "
              "not compared: the gate analyses score them again (eval/wherewhat_scoring.py, version history)."
              if n_old else "."), ""]

    md += ["## 2. Run integrity", "",
           "| condition | commit | local changes | attempts | status | items (distinct) | masked layers per token | visible share |",
           "|---|---|---|---|---|---|---|---|"]
    for d in conds:
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        rows = rows_of[d.name]
        vis = [r.get("visible_visual_frac") for r in rows if r.get("visible_visual_frac") is not None]
        vis_text = f"{min(vis):.3f} to {max(vis):.3f}" if vis else "n/a"
        md.append(f"| {d.name} | {str(meta.get('git_sha', '?'))[:9]} | {meta.get('git_dirty', '?')} | "
                  f"{len(meta.get('attempts', []))} | {meta.get('status', '?')} | {len(rows)} ({len({r['id'] for r in rows})}) | "
                  f"{mask_summary(rows)} | {vis_text} |")
    by_ds: Dict[str, Dict[str, List[str]]] = {}
    for name, rows in rows_of.items():
        by_ds.setdefault(rows[0]["dataset"], {})[name] = [r["id"] for r in rows]
    md.append("")
    for ds, cs in sorted(by_ds.items()):
        first = next(iter(cs.values()))
        same = all(v == first for v in cs.values())
        md.append(f"- {ds}: {len(cs)} conditions, {'the same' if same else 'DIFFERENT'} item ids in the same order.")
    md.append("")

    chart = [d for d in conds if rows_of[d.name][0]["dataset"] == "chartqa"]
    if chart:
        md += ["## 3. ChartQA: official relaxed accuracy and a format-lenient reading (sensitivity only)", "",
               "| condition | official | lenient | items rescued, by rule | year golds (scored correct) |",
               "|---|---|---|---|---|"]
        for d in chart:
            rows, texts = rows_of[d.name], load_texts(d) or {}
            rules = Counter()
            for r in rows:
                if r["score"] >= 1 or r["id"] not in texts:
                    continue
                ans = answer_text(texts[r["id"]], r.get("model_key") == "instruct")
                rule = chartqa_lenient_rule(str(r["gold"]), ans) if ans else None
                if rule:
                    rules[rule] += 1
            off = 100 * sum(r["score"] for r in rows) / len(rows)
            years = [r for r in rows if _YEAR.fullmatch(str(r["gold"]).strip())]
            md.append(f"| {d.name} | {off:.1f} | {off + 100 * sum(rules.values()) / len(rows):.1f} | "
                      f"{', '.join(f'{k} {v}' for k, v in rules.most_common()) or 'none'} | "
                      f"{len(years)} ({sum(r['score'] >= 1 for r in years)}) |")
        md += ["", "Gates use the official column. The lenient column shows how much of a ChartQA difference could be",
               "formatting.", ""]
    return "\n".join(md) + "\n"


def main() -> None:
    """Audit the named experiments and write results/audit.md for each."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("experiments", nargs="+", help="experiment ids, e.g. E016 E017")
    ap.add_argument("--no-write", action="store_true", help="print only")
    args = ap.parse_args()
    for eid in args.experiments:
        exp = find_experiment(eid)
        text = audit(exp)
        if not args.no_write:
            (exp / "results" / "audit.md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
