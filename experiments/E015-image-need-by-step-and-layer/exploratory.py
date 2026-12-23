"""E015, exploratory follow-up (decided 2026-12-22, after the results, NOT pre-registered, it decides nothing).

Why: G16's A1 ratio is relative (hidden from step t against hidden from step 0, on the steps from t), so it says
how much of the late need the text carries. It does not say where in the trace the need is large. This splits the
KL of the pass that hides the image from step 0 into the fixed thinking segments:

  mean KL per step in each segment, the segment's share of all KL mass, and its share of all thinking steps,
  pooled over traces (the null pass, the masked kernel with nothing hidden, is beside it as the round off level).

Usage (from the repo root): python experiments/E015-image-need-by-step-and-layer/exploratory.py
Reads results/map/results.jsonl and writes results/exploratory.md."""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from cuekeep.eval.tf_measures import segments  # noqa: E402

RES = REPO / "experiments/E015-image-need-by-step-and-layer/results"


def main() -> None:
    """Split the KL of hiding the image from step 0 into fixed segments of the trace."""
    rows = [json.loads(line) for line in open(RES / "map/results.jsonl")]
    names = ["0-64", "64-256", "256-1024", "1024-end"]
    mass = {p: {n: 0.0 for n in names} for p in ("img@0/all", "null")}
    steps = {n: 0 for n in names}
    for r in rows:
        end = r["think_end"] if r["think_end"] is not None else r["T"]
        passes = {p["pass"]: p for p in r["passes"]}
        for name, (a, b) in segments(end).items():
            if a >= end:
                continue
            n = min(b, end) - a
            steps[name] += n
            for p in mass:
                mass[p][name] += passes[p]["kl_seg"][name] * n
    total, total_steps = sum(mass["img@0/all"].values()), sum(steps.values())
    lines = [
        "## E015 exploratory: where in the trace the need for the image sits (not pre-registered)",
        "",
        f"{len(rows)} traces, median length {st.median(r['T'] for r in rows):.0f} tokens. Image hidden from step 0 in every",
        "layer, teacher-forced on the unmasked trace; thinking steps only, pooled over traces.",
        "",
        "| thinking steps | share of steps | mean KL per step, image hidden (nats) | null pass | share of all KL |",
        "|---|---|---|---|---|",
    ]
    for n in names:
        lines.append(
            f"| {n} | {100 * steps[n] / total_steps:.1f} % | {mass['img@0/all'][n] / steps[n]:.3f} "
            f"| {mass['null'][n] / steps[n]:.4f} | {100 * mass['img@0/all'][n] / total:.1f} % |"
        )
    first = mass["img@0/all"]["0-64"] + mass["img@0/all"]["64-256"]
    lines += [
        "",
        f"The first 256 steps hold {100 * first / total:.1f} % of the KL mass in "
        f"{100 * (steps['0-64'] + steps['64-256']) / total_steps:.1f} % of the steps.",
        "",
        "KL here is how far the next-token prediction moves on a fixed text. It is not accuracy, and a large share early",
        "does not show the late steps are free of the image: G16's A1 (hidden from t only) says they are not.",
    ]
    (RES / "exploratory.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
