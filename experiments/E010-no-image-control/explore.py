"""Exploratory follow-ups to G11 (not pre-registered, so they decide nothing).

Reads the eight condition runs that the G11 analysis used and prints, for each arm:
  1. how each condition's wrong items split into a wrong answer and no answer (hit the 8,192 cap),
  2. accuracy on the items where no condition hit the cap (selected on an outcome, so only indicative),
  3. accuracy by question type (free form is a lower bound under the rule based scorer),
  4. DSTP's trigger statistics, and whether its trigger rate per item (triggers per 1,000 output tokens)
     separates the items where FastV pruning changes the outcome (AUROC and permutation p).

Usage:
    python experiments/E010-no-image-control/explore.py experiments/E010-no-image-control/results
The folder holds `analysis_<ts>.runs_used.json` and one folder per run (curated copies). You can also pass the
analysis run directory under runs/ instead."""
from __future__ import annotations

import json
import random
import statistics as st
import sys
from pathlib import Path

CONDS = ("full", "fastv33", "dstp", "blank")


def load(folder: Path) -> dict:
    """The rows of each condition that the analysis used, by item id."""
    used_files = sorted(folder.glob("*runs_used.json"))
    used = json.loads(used_files[-1].read_text())
    out = {}
    for key, path in used.items():
        local = folder / Path(path).name / "results.jsonl"
        src = local if local.exists() else Path(path) / "results.jsonl"
        out[key] = {r["id"]: r for r in map(json.loads, src.read_text().splitlines()) if r}
    return out


def auroc(pos, neg) -> float:
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def perm_p(pos, neg, reps: int = 5000, seed: int = 0) -> float:
    a = auroc(pos, neg)
    vals, k, rng, hits = list(pos) + list(neg), len(pos), random.Random(seed), 0
    for _ in range(reps):
        rng.shuffle(vals)
        hits += abs(auroc(vals[:k], vals[k:]) - 0.5) >= abs(a - 0.5)
    return (hits + 1) / (reps + 1)


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}" if n else "—"


def arm_report(data: dict, arm: str) -> str:
    """The exploratory tables for one version arm."""
    R = {c: data[f"{arm}/{c}"] for c in CONDS}
    ids = sorted(R["full"])
    n = len(ids)
    out = [f"## Arm {arm}", "", "### Where the wrong items go", "",
           "| condition | correct | wrong answer | no answer (hit cap) |", "|---|---|---|---|"]
    for c in CONDS:
        corr = sum(bool(R[c][i]["correct"]) for i in ids)
        cap = sum((not R[c][i]["correct"]) and R[c][i]["hit_cap"] for i in ids)
        out.append(f"| {c} | {corr} | {n - corr - cap} | {cap} |")
    fr = [i for i in ids if R["full"][i]["correct"] and not R["fastv33"][i]["correct"]]
    out += ["", f"Items full gets right and FastV gets wrong: {len(fr)}; FastV hit the cap on "
            f"{sum(R['fastv33'][i]['hit_cap'] for i in fr)} of them."]
    both = [i for i in ids if not R["full"][i]["hit_cap"] and not R["fastv33"][i]["hit_cap"]]
    out.append(f"Median output tokens where neither full nor FastV hit the cap (n = {len(both)}): "
               f"full {st.median(R['full'][i]['output_tokens'] for i in both):.0f}, "
               f"FastV {st.median(R['fastv33'][i]['output_tokens'] for i in both):.0f}.")

    sub = [i for i in ids if not any(R[c][i]["hit_cap"] for c in CONDS)]
    out += ["", f"### Items where no condition hit the cap (n = {len(sub)}; selected on an outcome)", "",
            "| " + " | ".join(CONDS) + " |", "|" + "---|" * len(CONDS),
            "| " + " | ".join(pct(sum(bool(R[c][i]["correct"]) for i in sub), len(sub)) for c in CONDS) + " |"]

    out += ["", "### Accuracy by question type (%)", "", "| type | n | " + " | ".join(CONDS) + " |",
            "|---|---|" + "---|" * len(CONDS)]
    for qt in sorted({R["full"][i]["question_type"] for i in ids}):
        s = [i for i in ids if R["full"][i]["question_type"] == qt]
        out.append(f"| {qt} | {len(s)} | " + " | ".join(pct(sum(bool(R[c][i]["correct"]) for i in s), len(s)) for c in CONDS) + " |")

    D, F, P = R["dstp"], R["full"], R["fastv33"]
    trig = [D[i]["dstp_triggers"] for i in ids]
    rate = {i: 1000 * D[i]["dstp_triggers"] / max(D[i]["output_tokens"], 1) for i in ids}
    with_t = [i for i in ids if D[i]["dstp_triggers"]]
    out += ["", "### DSTP's trigger", "",
            f"- Items with no trigger: {sum(t == 0 for t in trig)} of {n}. Triggers per item: median "
            f"{st.median(trig):.0f}, mean {st.mean(trig):.1f}, max {max(trig)}. Per 1,000 output tokens: median "
            f"{st.median(rate.values()):.1f}.",
            f"- Detection score (cosine; fires below 0.75): per-item minimum, median {st.median(D[i]['dstp_score_min'] for i in ids):.3f}; "
            f"per-item mean, median {st.median(D[i]['dstp_score_mean'] for i in ids):.3f}.",
            f"- Mean visible visual fraction {st.mean(D[i]['visible_visual_frac'] for i in ids):.3f} (FastV: 0.333). "
            f"Tokens re-admitted per trigger, median over items with a trigger: "
            f"{st.median(D[i]['dstp_readmitted_mean'] for i in with_t):.1f}.",
            f"- Against FastV: DSTP right where FastV is wrong on {sum((not P[i]['correct']) and D[i]['correct'] for i in ids)} items; "
            f"FastV right where DSTP is wrong on {sum(P[i]['correct'] and not D[i]['correct'] for i in ids)}.",
            "", "| does the trigger rate separate... | positives | AUROC | permutation p |", "|---|---|---|---|"]
    labels = (("items where FastV changes correctness vs full", {i: F[i]["correct"] != P[i]["correct"] for i in ids}),
              ("items full gets right and FastV loses", {i: F[i]["correct"] and not P[i]["correct"] for i in ids}),
              ("items DSTP itself gets wrong", {i: not D[i]["correct"] for i in ids}))
    for name, lab in labels:
        pos = [rate[i] for i in ids if lab[i]]
        neg = [rate[i] for i in ids if not lab[i]]
        out.append(f"| {name} | {len(pos)} | {auroc(pos, neg):.2f} | {perm_p(pos, neg):.3f} |")
    return "\n".join(out)


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/E010-no-image-control/results")
    data = load(folder)
    print("# G11 exploratory follow-ups (not pre-registered)\n")
    print(f"Source: {folder}\n")
    for arm in ("vd", "vo"):
        print(arm_report(data, arm) + "\n")


if __name__ == "__main__":
    main()
