"""Audit of E025's curated runs and follow ups decided after the results. None of it was registered and
none of it changes gate G26 or the D1 reading.

    python experiments/E025-protect-the-opening-main/exploratory.py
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

from cuekeep.eval.gate_analysis import repeated_ngram_share  # noqa: E402
from cuekeep.eval.mathverse_scoring import rescore_rows  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
EXPS = ROOT / "experiments"
DEV = (EXPS / "E024-protect-the-opening-gate/results/sched256/results.jsonl",
       EXPS / "E013-mathverse-image-cutoff-timing/results/full/results.jsonl")
E026 = EXPS / "E026-second-model-8b/results/full/results.jsonl"
CONDS = ("full", "sched256", "prompt-matched", "dstp", "fastv-matched", "fastv33")
PAIRS = (("sched256", "fastv-matched"), ("sched256", "prompt-matched"), ("prompt-matched", "fastv-matched"),
         ("sched256", "fastv33"), ("sched256", "dstp"), ("dstp", "fastv33"), ("full", "sched256"))
CAP, OPENING, LOOP_SHARE = 8192, 256, 0.5


def jsonl(path: Path) -> list:
    """The rows of a jsonl file."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def texts_of(cond: str) -> dict:
    """The full generated texts saved next to a run, keyed by problem id."""
    with gzip.open(RESULTS / cond / "outputs.jsonl.gz", "rt") as f:
        return {r["id"]: r["text"] for r in map(json.loads, f)}


def mcnemar(a: int, b: int) -> float:
    """The exact two sided McNemar p value for a discordant problems one way and b the other."""
    n = a + b
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def right(r: dict) -> bool:
    """Correct and within the cap at which the gate is read."""
    return bool(r["correct"]) and r["output_tokens"] <= CAP


def done(r: dict) -> bool:
    """A trace that ended by itself within the cap."""
    return not r["hit_cap"] and r["output_tokens"] <= CAP


def split(x: dict, y: dict, ids: list) -> tuple:
    """(problems only x solves, problems only y solves) among the given ids."""
    return ([i for i in ids if right(x[i]) and not right(y[i])], [i for i in ids if right(y[i]) and not right(x[i])])


def acc(rows: dict, ids: list) -> float:
    """Accuracy in percent at the cap."""
    return 100 * sum(right(rows[i]) for i in ids) / len(ids)


def share(rows: dict, ids: list) -> float:
    """The mean visible image share over the first CAP steps, as the gate counts it."""
    return statistics.mean(rows[i]["visible_by_cap"][str(CAP)] for i in ids)


def share_ok(cond: str, r: dict) -> bool:
    """Whether a row shows the image share its condition should give."""
    t, v = r["output_tokens"], r["visible_visual_frac"]
    if cond == "full":
        return v > 0.999
    keep = r["kept_tokens"] / r["visual_tokens"]
    if cond == "dstp":
        return keep - 0.01 <= v <= 1.0
    want = (min(t, OPENING) + keep * max(t - OPENING, 0)) / t if cond == "sched256" else keep
    return abs(want - v) <= 0.01


def main() -> None:
    """Print the audit and the follow ups as Markdown."""
    raw = {c: {r["id"]: r for r in jsonl(RESULTS / c / "results.jsonl")} for c in CONDS}
    stored = {c: {i: bool(r["correct"]) for i, r in raw[c].items()} for c in CONDS}
    rows = {c: {r["id"]: r for r in rescore_rows(RESULTS / c, list(raw[c].values()))} for c in CONDS}
    ids = [r["id"] for r in jsonl(RESULTS / "full/results.jsonl")]
    order = sorted(ids, key=lambda i: int(rows["full"][i]["problem_index"]))
    dev = set().union(*[{r["id"] for r in jsonl(p)} for p in DEV])
    e026 = {r["id"] for r in jsonl(E026)}

    print("# E025: audit and exploratory follow-ups (decided after the results, none changes G26 or D1)\n\n## Audit\n")
    print(f"- Same problems in all six conditions: {all(set(rows[c]) == set(ids) for c in CONDS)} ({len(ids)}).")
    print(f"- Shared with the dev problems of E013 and E024: {len(set(ids) & dev)}.")
    print(f"- E026's 150 problems are among them: {len(e026 & set(ids))} of {len(e026)}.")
    for c in CONDS:
        changed = sum(bool(rows[c][i]["correct"]) != stored[c][i] for i in ids)
        off = sum(not share_ok(c, rows[c][i]) for i in ids)
        print(f"- {c}: {sum(right(rows[c][i]) for i in ids)} right at {CAP}, {changed} verdicts differ from run time, "
              f"{off} rows with an unexpected image share.")
    d = list(rows["dstp"].values())
    print(f"- dstp: {sum(r['dstp_triggers'] > 0 for r in d)} of {len(d)} traces triggered, "
          f"{1000 * sum(r['dstp_triggers'] for r in d) / sum(r['output_tokens'] for r in d):.1f} triggers per 1,000 tokens.")

    print(f"\n## Paired differences at {CAP} tokens, split by finishing\n")
    print("The analysis rows marked `finished` are differences in the share of traces that finish, not accuracy among "
          "finished traces.\n")
    print("| a − b | net problems (only a / only b) | p | finish rate a / b, % | both finish: n, a vs b right | p |")
    print("|---|---|---|---|---|---|")
    for a, b in PAIRS:
        x, y = rows[a], rows[b]
        g, l = split(x, y, ids)
        both = [i for i in ids if done(x[i]) and done(y[i])]
        bg, bl = split(x, y, both)
        fr = " / ".join(f"{100 * statistics.mean(done(v[i]) for i in ids):.1f}" for v in (x, y))
        print(f"| {a} − {b} | {len(g) - len(l):+d} ({len(g)} / {len(l)}) | {mcnemar(len(g), len(l)):.3g} | {fr} "
              f"| {len(both)}: {sum(right(x[i]) for i in both)} vs {sum(right(y[i]) for i in both)} "
              f"| {mcnemar(len(bg), len(bl)):.3g} |")

    print("\n## The budget match is an average over problems\n")
    print("Thirds by the full run's trace length, as in the analysis. `visible` is the mean share over the first "
          f"{CAP} steps. Matched and fastv33 differ only in the share, spread evenly.\n")
    by_len = sorted(ids, key=lambda i: (rows["full"][i]["output_tokens"], i))
    thirds = [by_len[:100], by_len[100:200], by_len[200:]]
    print("| third | accuracy: full / schedule / matched / fastv33 | visible: schedule / matched / fastv33 "
          "| schedule − matched, net | matched − fastv33, net |")
    print("|---|---|---|---|---|")
    for n, t in enumerate(thirds, 1):
        s, m, f = rows["sched256"], rows["fastv-matched"], rows["fastv33"]
        g, l = split(s, m, t)
        g2, l2 = split(m, f, t)
        print(f"| {n} | {acc(rows['full'], t):.0f} / {acc(s, t):.0f} / {acc(m, t):.0f} / {acc(f, t):.0f} "
              f"| {share(s, t):.3f} / {share(m, t):.3f} / {share(f, t):.3f} | {len(g) - len(l):+d} | {len(g2) - len(l2):+d} |")

    print("\n## Problems where the schedule saw no more of the image than matched FastV\n")
    print("The schedule shows more than the matched share only on short traces. These are the problems where its own "
          "share was at or below the matched one. The set depends on the schedule's own trace length, so it is a "
          "description and not a controlled test.\n")
    less = [i for i in ids if rows["sched256"][i]["visible_by_cap"][str(CAP)] <= rows["fastv-matched"][i]["visible_by_cap"][str(CAP)]]
    for a, b in (("sched256", "fastv-matched"), ("sched256", "prompt-matched")):
        g, l = split(rows[a], rows[b], less)
        print(f"- {a} − {b} on {len(less)} problems: {acc(rows[a], less):.1f} vs {acc(rows[b], less):.1f}, "
              f"{len(g)} / {len(l)}, p {mcnemar(len(g), len(l)):.3g}.")

    print("\n## Visible budget counted per generated token (at the cap)\n")
    for c in ("sched256", "prompt-matched", "fastv-matched"):
        v = list(rows[c].values())
        t = sum(min(r["output_tokens"], CAP) for r in v)
        print(f"- {c}: {sum(r['visible_by_cap'][str(CAP)] * min(r['output_tokens'], CAP) for r in v) / t:.3f} per token, "
              f"{share(rows[c], ids):.3f} as the mean over problems.")

    print("\n## Shared opening with the full run\n")
    full = texts_of("full")
    for c in ("sched256", "prompt-matched", "fastv-matched"):
        out = texts_of(c)
        print(f"- {c}: median {statistics.median(len(os.path.commonprefix([out[i], full[i]])) for i in ids):.0f} characters.")


def loops() -> None:
    """Print how many of the traces unfinished at the cap were repeating themselves when they reached it. The
    repeated 8 gram measure of the gate analyses is applied to words, because token ids stay on the server."""
    print("\n## Are the unfinished traces loops?\n")
    print("Share of repeated word 8-grams in the last 1,000 words, loop at 50 % or more. For a trace that runs past "
          f"{CAP} tokens the text is cut at about that point.\n")
    print("| condition | unfinished at 8,192 | of those loops | finished later, by 16,384 |")
    print("|---|---|---|---|")
    for c in CONDS:
        rows = {r["id"]: r for r in jsonl(RESULTS / c / "results.jsonl")}
        out = texts_of(c)
        open_ = [i for i, r in rows.items() if not done(r)]
        looped = 0
        for i in open_:
            words = out[i].split()
            cut = words[:int(len(words) * min(1.0, CAP / rows[i]["output_tokens"]))]
            looped += len(cut) >= 16 and repeated_ngram_share(cut) >= LOOP_SHARE
        print(f"| {c} | {len(open_)} | {looped} | {sum(not rows[i]['hit_cap'] for i in open_)} |")


if __name__ == "__main__":
    main()
    loops()
