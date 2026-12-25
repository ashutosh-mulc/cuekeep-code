"""E015, exploratory follow-up on the DSTP rerun (2026-12-24, after the results, NOT pre-registered, decides nothing).

Why: the first DSTP passes used one joint softmax for the re-selection and applied it in the step of the trigger. The
rerun follows the paper (two softmaxes, applied from the next step). This puts the two side by side and counts problems,
because a repair pooled over problems could be driven by a few of them.

Usage (from the repo root): python experiments/E015-image-need-by-step-and-layer/exploratory_dstp.py
Reads results/dstp and results/dstp_joint_softmax and writes results/exploratory_dstp.md."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
RUNS = (("first run (joint softmax, same step)", "dstp_joint_softmax"), ("rerun (as in the paper)", "dstp"))
SEGMENTS = ("0-64", "64-256", "256-1024", "1024-end")


def load(folder: str) -> list:
    """One dict of passes per problem, in problem order, with the five random-timing seeds averaged."""
    out = []
    for r in sorted(map(json.loads, (RES / folder / "results.jsonl").read_text().splitlines()), key=lambda r: r["id"]):
        p = {x["pass"]: x for x in r["passes"]}
        seeds = [v for k, v in p.items() if k.startswith("dstp-random")]
        seg = {s: [v["kl_seg"][s] for v in seeds if v["kl_seg"].get(s) is not None] for s in SEGMENTS}
        p["dstp-random"] = {"kl_all": np.mean([v["kl_all"] for v in seeds]), "vis": np.mean([v["vis"] for v in seeds]),
                            "kl_seg": {s: float(np.mean(v)) if v else None for s, v in seg.items()}}
        out.append({"T": r["T"], "passes": p})
    return out


def main() -> None:
    """Write the side by side tables."""
    md = ["# E015 exploratory: the DSTP rerun beside the first run (not pre-registered; decides nothing)", "",
          "Repair is the share of FastV's KL departure from the full model that a condition removes, over all steps of 83",
          "replayed traces. The four right columns are the same share within one part of the thinking.", ""]
    for label, folder in RUNS:
        data = load(folder)
        rng = np.random.default_rng(0)
        draw = rng.integers(0, len(data), (10000, len(data)))
        kl = {c: np.array([d["passes"][c]["kl_all"] for d in data])
              for c in ("fastv33", "dstp", "dstp-random", "fastv-matched", "sched256")}
        base = kl["fastv33"]
        md += [f"## {label}", "", "| condition | repair [95 % CI] | visible share | problems closer to Full than FastV | "
               + " | ".join(SEGMENTS) + " |", "|---|---|---|---|" + "---|" * len(SEGMENTS)]
        for c in ("dstp", "dstp-random", "fastv-matched", "sched256"):
            lo, hi = np.quantile(1 - kl[c][draw].sum(1) / base[draw].sum(1), [0.025, 0.975])
            seg = []
            for s in SEGMENTS:
                have = [(d["passes"][c]["kl_seg"][s], d["passes"]["fastv33"]["kl_seg"][s]) for d in data
                        if d["passes"]["fastv33"]["kl_seg"].get(s) is not None]
                seg.append(f"{1 - sum(a for a, _ in have) / sum(b for _, b in have):.3f}")
            md.append(f"| {c} | {1 - kl[c].sum() / base.sum():.3f} [{lo:.3f}, {hi:.3f}] | "
                      f"{np.mean([d['passes'][c]['vis'] for d in data]):.3f} | {(kl[c] < base).sum()} of {len(data)} | "
                      + " | ".join(seg) + " |")
        trig = np.array([d["passes"]["dstp"]["dstp_triggers"] for d in data])
        steps = np.array([d["T"] for d in data])
        md += ["", (f"- DSTP is closer to Full than random timing on {(kl['dstp'] < kl['dstp-random']).sum()} of {len(data)} "
               f"problems, and than FastV at DSTP's own budget on {(kl['dstp'] < kl['fastv-matched']).sum()}."),
               f"- Triggers per trace: median {np.median(trig):.0f}, or {np.mean(100 * trig / steps):.2f} per 100 steps on average.", ""]
    a, b = (load(f) for _, f in RUNS)
    same = all(x["passes"][c] == y["passes"][c] for x, y in zip(a, b) for c in ("fastv33", "sched128", "sched256", "sched512"))
    md += ["The passes that the change does not touch (FastV and the three schedules) are "
           + ("identical" if same else "NOT identical") + " in the two runs, on every problem and in every stored number.", ""]
    text = "\n".join(md)
    (RES / "exploratory_dstp.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
