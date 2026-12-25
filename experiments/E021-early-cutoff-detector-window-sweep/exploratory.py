"""Audit of E021's curated runs and follow ups decided after the results. None of it was registered and
none of it changes gate G22.

    python experiments/E021-early-cutoff-detector-window-sweep/exploratory.py
"""
from __future__ import annotations

import gzip
import json
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cuekeep.eval.mathverse_scoring import rescore_rows  # noqa: E402

HERE = Path(__file__).resolve().parent / "results"
E13 = ROOT / "experiments/E013-mathverse-image-cutoff-timing/results"
E24 = ROOT / "experiments/E024-protect-the-opening-gate/results"
RUNS = {"full": E13 / "full", "0 %": E13 / "img-f0", "2 %": HERE / "img-f02", "5 %": HERE / "img-f05",
        "10 %": HERE / "img-f10", "15 %": HERE / "img-f15", "25 %": E13 / "img-f25", "50 %": E13 / "img-f50",
        "75 %": E13 / "img-f75", "schedule": E24 / "sched256", "FastV, schedule's budget": E24 / "fastv-matched"}
OPENING = 256
FASTV = "FastV, schedule's budget"
OBJ = r"(?:image|diagram|figure|picture|graph)"
BLIND = re.compile(rf"(?:can(?:'|no)?t|cannot|unable to) (?:actually |really )?(?:see|view|access) (?:the|any|an) {OBJ}"
                   rf"|(?:since|as|but) (?:i|we) can(?:'|no)t see"
                   rf"|no {OBJ} (?:is |was |has been )?(?:provided|visible|given|shown|attached)"
                   rf"|without (?:seeing |the |an |access to the )(?:actual )?{OBJ}", re.I)


def load(path: Path) -> dict:
    """One run's rows under the current scorer, keyed by problem id, each with its full text."""
    raw = [json.loads(line) for line in (path / "results.jsonl").read_text().splitlines()]
    stored = {r["id"]: bool(r["correct"]) for r in raw}
    with gzip.open(path / "outputs.jsonl.gz", "rt") as f:
        texts = {o["id"]: o["text"] for o in map(json.loads, f)}
    return {r["id"]: {**r, "text": texts[r["id"]], "stored": stored[r["id"]]} for r in rescore_rows(path, raw)}


def mcnemar(a: int, b: int) -> float:
    """The exact two sided McNemar p value for a discordant problems one way and b the other."""
    n = a + b
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def paired(x: dict, y: dict, ids: list) -> str:
    """x minus y in points with a bootstrap interval, the discordant counts and McNemar's p."""
    d = np.array([bool(x[i]["correct"]) - int(bool(y[i]["correct"])) for i in ids])
    draws = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    a, b = int((d == 1).sum()), int((d == -1).sum())
    return f"{100 * d.mean():+.1f} [{100 * lo:.1f}, {100 * hi:.1f}] | {a} / {b} | {mcnemar(a, b):.3g}"


def auroc(pos: list, neg: list) -> float:
    """The probability that a value from pos is above one from neg, counting ties as half."""
    return statistics.mean((p > n) + 0.5 * (p == n) for p in pos for n in neg)


def gate_check() -> None:
    """Recompute G22's primary numbers from the sweep rows without the analysis code."""
    with gzip.open(HERE / "sweep/results.jsonl.gz", "rt") as f:
        units = [json.loads(line) for line in f]
    out = {}
    for name, fracs in (("early", (0.02, 0.05, 0.10)), ("late", (0.5, 0.75))):
        mask, null = [], []
        for u in units:
            sig = ((u["windows"].get("32") or {}).get("signals") or {}).get("rvis_cos/1")
            if u["frac"] in fracs and sig and None not in sig:
                mask.append(sig[0] - sig[1])
                null.append(sig[2] - sig[3])
        out[name] = auroc(mask, null)
        print(f"- {name}: {len(mask)} units, AUROC {out[name]:.3f}.")
    print(f"- Early minus late: {out['early'] - out['late']:+.3f}.")


def main() -> None:
    """Print the audit and the follow ups as Markdown."""
    runs = {k: load(p) for k, p in RUNS.items()}
    ids = [i for i in runs["2 %"] if all(i in r for r in runs.values())]
    print("# E021: audit and exploratory follow-ups (decided after the results, none changes G22)\n\n## Audit\n")
    for k in ("2 %", "5 %", "10 %", "15 %"):
        r = runs[k]
        print(f"- {k}: {len(r)} rows, {sum(bool(v['correct']) != v['stored'] for v in r.values())} verdicts differ "
              "after rescoring from raw outputs.")
    gate_check()

    print(f"\n## Accuracy by when the whole image is hidden ({len(ids)} problems)\n")
    print("Problems were chosen because G11's full trace finished. E013's and E024's runs come from other days.\n")
    print("| image hidden from | median step | accuracy % | hit cap % | visible share | full − this, points [95 % CI] "
          "| gained / lost | p | says it cannot see, % |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, r in runs.items():
        v = [r[i] for i in ids]
        steps = [x["mask_from_step"] for x in v if x.get("mask_from_step") is not None]
        step = f"{statistics.median(steps):.0f}" if steps else ""
        diff = " |  | " if k == "full" else paired(runs["full"], r, ids)
        print(f"| {k} | {step} | {100 * statistics.mean(bool(x['correct']) for x in v):.1f} "
              f"| {100 * statistics.mean(bool(x['hit_cap']) for x in v):.1f} "
              f"| {statistics.mean(x['visible_visual_frac'] for x in v):.3f} | {diff} "
              f"| {100 * statistics.mean(bool(BLIND.search(x['text'])) for x in v):.1f} |")

    print("\n## Hiding the whole image early against pruning\n")
    print("| a − b | points [95 % CI] | gained / lost | p |\n|---|---|---|---|")
    for a, b in (("schedule", "10 %"), ("schedule", "15 %"), ("10 %", "FastV, schedule's budget"),
                 ("15 %", "FastV, schedule's budget"), ("schedule", "FastV, schedule's budget")):
        print(f"| {a} − {b} | {paired(runs[a], runs[b], ids)} |")

    print("\n## The closest thing to removing the image at step 256\n")
    print("For each problem, the cutoff run whose mask starts nearest to step 256, kept if it starts between 200 and "
          "400. \n")
    near = {}
    for i in ids:
        opts = [runs[k][i] for k in ("2 %", "5 %", "10 %", "15 %", "25 %", "50 %") if i in runs[k]]
        best = min(opts, key=lambda x: abs(x["mask_from_step"] - OPENING))
        if 200 <= best["mask_from_step"] <= 400:
            near[i] = best
    keep = list(near)
    print(f"{len(keep)} problems, median step {statistics.median(near[i]['mask_from_step'] for i in keep):.0f}. Accuracy: "
          f"removed {100 * statistics.mean(bool(near[i]['correct']) for i in keep):.1f}, "
          + ", ".join(f"{k} {100 * statistics.mean(bool(runs[k][i]['correct']) for i in keep):.1f}"
                      for k in ("schedule", "FastV, schedule's budget", "full")) + ".\n")
    print("| a − b | points [95 % CI] | gained / lost | p |\n|---|---|---|---|")
    print(f"| schedule − removed near 256 | {paired(runs['schedule'], near, keep)} |")
    print(f"| removed near 256 − FastV, schedule's budget | {paired(near, runs[FASTV], keep)} |")


if __name__ == "__main__":
    main()
