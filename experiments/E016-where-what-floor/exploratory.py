"""E016, exploratory follow-ups (written 2026-12-22, after the results, NOT pre-registered, they decide nothing).

G17 passed on its pre-registered rule (Thinking's Full minus No image at least 20 points on all four datasets).
These follow-ups read what lies under the eight Thinking and eight Instruct runs, for the paper and for the
later gates, which reuse these Full runs as their baselines:

  A. No image: what each model answers without the image, and why a few items still score (chance on yes or no,
     years that relaxed accuracy accepts, answers a language prior gives, boxes covering most of the image).
  B. Thinking against Instruct on Full, paired per item: difference, bootstrap 95 % interval, items each model
     wins, exact sign test. ChartQA also under the lenient reading of format in scripts/audit_wherewhat.py.
  C. The TextVQA items on which the two models differ (Thinking is the weaker reader here).

The scoring audit (rescoring from raw outputs, run integrity, ChartQA format sensitivity) is in
results/audit.md, written by `python scripts/audit_wherewhat.py E016`.

Usage (from the repo root): python experiments/E016-where-what-floor/exploratory.py
Reads experiments/E016-where-what-floor/results and writes results/exploratory.md there."""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
import random
import re
import statistics as st
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "experiments/E016-where-what-floor/results"
OUT = RES / "exploratory.md"
DATASETS = ("refcoco", "textvqa", "countbench", "chartqa")

_spec = importlib.util.spec_from_file_location("audit_wherewhat", REPO / "scripts/audit_wherewhat.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


def load(name: str) -> dict[str, dict]:
    rows = [json.loads(l) for l in (RES / name / "results.jsonl").read_text().splitlines() if l.strip()]
    return {r["id"]: r for r in rows}


def texts(name: str) -> dict[str, str]:
    with gzip.open(RES / name / "outputs.jsonl.gz", "rt") as f:
        return {o["id"]: o["text"] for o in (json.loads(l) for l in f if l.strip())}


def paired(a: dict[str, float], b: dict[str, float], n: int = 10000, seed: int = 0) -> str:
    """The paired difference a minus b in points, with its bootstrap interval, win counts and sign test."""
    ids = sorted(a)
    d = [100 * (a[i] - b[i]) for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    k, m = min(pos, neg), pos + neg
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    return f"{st.mean(d):+.1f} [{means[int(0.025 * n)]:+.1f}, {means[int(0.975 * n) - 1]:+.1f}] | {pos} / {neg} | {p:.2g}"


def lenient_scores(name: str) -> dict[str, float]:
    """ChartQA scores where an answer that is wrong only in its format counts as right."""
    rows, tx = load(name), texts(name)
    out = {}
    for i, r in rows.items():
        ans = audit.answer_text(tx[i], r.get("model_key") == "instruct")
        rescued = r["score"] < 1 and ans and audit.chartqa_lenient_rule(str(r["gold"]), ans)
        out[i] = 1.0 if rescued else r["score"]
    return out


def why_blank_scores(ds: str, r: dict) -> str:
    """Why an item scored above 0 without the image (one short category)."""
    gold = str(r["gold"]).strip()
    if ds == "chartqa":
        if gold.lower() in ("yes", "no"):
            return "yes/no"
        return "a year (5 % tolerance)" if re.fullmatch(r"(19|20)\d\d", gold) else "other"
    if ds == "refcoco":
        g = r["gt_box_rel"]
        big = (g[2] - g[0]) * (g[3] - g[1]) / 1e6 >= 0.5
        return "near-whole-image box, target over half the image" if big else "box where the words point (right, bottom)"
    return "a guessed count" if ds == "countbench" else "an answer the question suggests"


def main() -> str:
    """Build the exploratory report of E016."""
    md = ["# E016 exploratory follow-ups (not pre-registered; decide nothing)", "",
          "100 items per dataset, the same items in every condition. Thinking = Qwen3-VL-4B-Thinking (8,192-token cap),",
          "Instruct = Qwen3-VL-4B-Instruct (512). Scores are the pre-registered metrics unless a row says otherwise.", ""]

    md += ["## A. No image: what the models answer, and why some items still score", "",
           "| condition | score | answer parsed | most common answers | items above 0, and why |", "|---|---|---|---|---|"]
    for m in ("t", "i"):
        for ds in DATASETS:
            rows = load(f"{m}-{ds}-blank")
            common = Counter((r["extracted_answer"] or "(none)")[:24] for r in rows.values()).most_common(3)
            pos = [r for r in rows.values() if r["score"] > 0]
            why = Counter(why_blank_scores(ds, r) for r in pos)
            md.append(f"| {m}-{ds}-blank | {100 * st.mean(r['score'] for r in rows.values()):.1f} | "
                      f"{sum(r['parsed'] for r in rows.values())} | "
                      + ", ".join(f"`{a}` {n}" for a, n in common) + " | "
                      + (", ".join(f"{k} {v}" for k, v in why.most_common()) or "none") + " |")
    yr = [r for r in load("t-chartqa-blank").values() if re.fullmatch(r"(19|20)\d\d", str(r["gold"]).strip())]
    md += ["", f"ChartQA has {len(yr)} items whose answer is a year. Relaxed accuracy reads a year as a number with 5 % "
           "tolerance, so any year within about ±100 years of the gold counts as correct. Without the image, Thinking "
           "answered " + ", ".join(f"{r['extracted_answer']} for {r['gold']}" for r in yr)
           + f": all {sum(r['score'] >= 1 for r in yr)} were scored correct. These items cannot show a reading loss.", ""]

    md += ["## B. Thinking against Instruct on Full, paired per item", "",
           "| dataset | Thinking | Instruct | Thinking − Instruct, pts [95% CI] | items Thinking / Instruct better | p (exact sign) |",
           "|---|---|---|---|---|---|"]
    for ds in DATASETS:
        t = {i: r["score"] for i, r in load(f"t-{ds}-full").items()}
        s = {i: r["score"] for i, r in load(f"i-{ds}-full").items()}
        md.append(f"| {ds} | {100 * st.mean(t.values()):.1f} | {100 * st.mean(s.values()):.1f} | {paired(t, s)} |")
    t, s = lenient_scores("t-chartqa-full"), lenient_scores("i-chartqa-full")
    md.append(f"| chartqa, format-lenient | {100 * st.mean(t.values()):.1f} | {100 * st.mean(s.values()):.1f} | {paired(t, s)} |")
    md += ["", "Thinking writes a unit or a qualifier where ChartQA's gold has none (\"56.6%\" for 56.6) far more often than",
           "Instruct does, and the official metric marks those wrong. The ChartQA comparison between the models therefore",
           "depends on formatting. Gates compare conditions within one model, where this matters only if pruning changes",
           "how the model formats its answers.", ""]

    md += ["## C. TextVQA items on which Thinking and Instruct differ", "",
           "| item | Thinking: answer (score) | Instruct: answer (score) | most common references |", "|---|---|---|---|"]
    tt, ii = load("t-textvqa-full"), load("i-textvqa-full")
    diff = sorted((i for i in tt if abs(tt[i]["score"] - ii[i]["score"]) > 1e-9),
                  key=lambda i: tt[i]["score"] - ii[i]["score"])
    for i in diff:
        refs = ", ".join(f"{a} ({n})" for a, n in Counter(tt[i]["gold"]).most_common(2))
        md.append(f"| {i} | `{tt[i]['extracted_answer']}` ({tt[i]['score']:.1f}) | `{ii[i]['extracted_answer']}` "
                  f"({ii[i]['score']:.1f}) | {refs} |")
    worse = sum(tt[i]["score"] < ii[i]["score"] for i in diff)
    md += ["", f"Thinking scores lower on {worse} of these {len(diff)} items. Most are misread or partly read text (`CCS-12`",
           "for ccsg-12, `WELCOME USBB BOWLERS` for welcome usbc bowlers, `11:20` for 11:19) or an answer to another",
           "reading of the question (`stop sign` for stop, `Pringles` for stix). Only `GoWest!` (go west!) is a matter of",
           "form. The TextVQA gap between the models is in the answers, not in the metric."]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    text = main()
    OUT.write_text(text)
    print(text)
