"""E023, exploratory follow-up (decided 2026-12-24, after the results, NOT pre-registered, it decides nothing).

Why: G24 gives one noise band per condition. This asks where the noise sits, by trace length, and whether E017's
result (H1) and E018's verdict hold when both sides are read from the reruns.

Usage (from the repo root): python experiments/E023-where-what-noise-floor/exploratory.py
Reads the curated results of E016, E017, E018 and E023 and writes results/exploratory.md."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from cuekeep.eval.wherewhat_analysis import compare, contrast, current_rows, score

EXP = REPO / "experiments"
HERE = EXP / "E023-where-what-noise-floor/results"
E16, E17, E18 = (EXP / d / "results" for d in ("E016-where-what-floor", "E017-where-what-h1-split",
                                              "E018-where-what-h2-reasoning"))
BINS = ((0, 100), (100, 200), (200, 500), (500, 10**9))


def texts(d: Path) -> dict:
    """The full output text of every item in a run folder."""
    with gzip.open(d / "outputs.jsonl.gz", "rt") as f:
        return {o["id"]: o["text"] for o in (json.loads(line) for line in f if line.strip())}


def main() -> None:
    """Compare every rerun with its first run and write the report."""
    md = ["# E023 exploratory follow-ups (not pre-registered; decide nothing)", "",
          "## A. What a rerun reproduces", "",
          "| condition | same text, of 100 | score changed | up / down | cap hits, first run and rerun |", "|---|---|---|---|---|"]
    pooled, changed = [], []
    for d in sorted(p for p in HERE.iterdir() if p.is_dir()):
        name = d.name[: -len("-rerun")]
        first = next(b / name for b in (E16, E17) if (b / name).is_dir())
        a, b = ({r["id"]: r for r in current_rows(x)} for x in (first, d))
        ta, tb = texts(first), texts(d)
        up = down = same = 0
        for i in sorted(a):
            delta = score(b[i]) - score(a[i])
            up, down, same = up + (delta > 0), down + (delta < 0), same + (ta[i] == tb[i])
            if name.startswith("t-"):
                pooled.append((a[i]["output_tokens"], delta != 0, ta[i] == tb[i]))
            if delta:
                changed.append(f"| {name} | {i} | {score(a[i]):.1f} | {score(b[i]):.1f} | {a[i]['output_tokens']} | "
                               f"{b[i]['output_tokens']}{' (cap)' if b[i]['hit_cap'] else ''} |")
        caps = [sum(bool(r["hit_cap"]) for r in x.values()) for x in (a, b)]
        md.append(f"| {name} | {same} | {up + down} | {up} / {down} | {caps[0]}, {caps[1]} |")
    md += ["", "## B. Noise by length of the first run's trace (Thinking, 6 conditions, 600 items)", "",
           "| tokens in the first run | items | same text | score changed |", "|---|---|---|---|"]
    for lo, hi in BINS:
        k = [p for p in pooled if lo <= p[0] < hi]
        label = f"{lo} to {hi - 1}" if hi < 10**9 else f"{lo} or more"
        md.append(f"| {label} | {len(k)} | {100 * sum(p[2] for p in k) / len(k):.0f} % | {sum(p[1] for p in k)} "
                  f"({100 * sum(p[1] for p in k) / len(k):.1f} %) |")
    md += ["", "## C. Every item whose score changed", "",
           "| condition | item | first score | rerun score | first tokens | rerun tokens |", "|---|---|---|---|---|---|", *changed]

    runs = {f"t-{ds}-{c}{s}": current_rows((HERE if s else base) / f"t-{ds}-{c}{s}")
            for ds in ("refcoco", "textvqa") for c, base in (("full", E16), ("fastv", E17)) for s in ("", "-rerun")}
    md += ["", "## D. H1 read from the reruns (FastV − Full, points)", "", "| task | first runs | reruns |", "|---|---|---|"]
    for ds in ("refcoco", "textvqa"):
        cells = []
        for s in ("", "-rerun"):
            c = compare(runs, f"t-{ds}-fastv{s}", f"t-{ds}-full{s}")
            cells.append(f"{c['diff']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]")
        md.append(f"| {ds} | {cells[0]} | {cells[1]} |")
    for ds in ("countbench", "chartqa"):
        runs[f"t-{ds}-fastv"] = current_rows(E18 / f"t-{ds}-fastv")
        runs[f"t-{ds}-full"] = current_rows(E16 / f"t-{ds}-full")
        runs[f"t-{ds}-full-rerun"] = current_rows(HERE / f"t-{ds}-full-rerun")
    md += ["", "G19's quantity (counting change minus chart change, needs to be −10 or lower), with Full read from:", ""]
    for s, label in (("", "the first run"), ("-rerun", "the rerun")):
        v = contrast(runs, [("t-countbench-fastv", f"t-countbench-full{s}"), ("t-chartqa-fastv", f"t-chartqa-full{s}")], [1, -1])
        md.append(f"- {label}: {v['value']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]")
    text = "\n".join(md) + "\n"
    (HERE / "exploratory.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
