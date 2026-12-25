"""E019, exploratory follow-up (decided 2026-12-24, after the results, NOT pre-registered, it decides nothing).

Why: G20 reads `budget` because neither method met both of its rules. That label hides which rule each method missed
and by how much. This compares every way of spending 25 % of the image tokens on the same items (FastV and Random
from E017, the rest from E019) with Full (E016), and checks how firm the verdict is.

Usage (from the repo root): python experiments/E019-where-what-h3-selection/exploratory.py
Reads the curated results of E016, E017, E019 and E023 and writes results/exploratory.md."""
from __future__ import annotations

import sys
from pathlib import Path
from statistics import median

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from cuekeep.eval.gate_stats import mcnemar_exact
from cuekeep.eval.wherewhat_analysis import current_rows, score

EXP = REPO / "experiments"
SOURCE = {"full": "E016-where-what-floor", "fastv": "E017-where-what-h1-split", "random": "E017-where-what-h1-split",
          "divprune": "E019-where-what-h3-selection", "divprune-k0": "E019-where-what-h3-selection",
          "downsample": "E019-where-what-h3-selection", "full-rerun": "E023-where-what-noise-floor",
          "fastv-rerun": "E023-where-what-noise-floor"}
TASK = {"refcoco": "RefCOCO", "textvqa": "TextVQA"}
N_BOOT = 20000


def main() -> None:
    """Load the runs, compute every table and write the report."""
    rows = {ds: {c: {r["id"]: r for r in current_rows(EXP / e / "results" / f"t-{ds}-{c}")} for c, e in SOURCE.items()}
            for ds in TASK}
    ids = {ds: sorted(rows[ds]["full"]) for ds in TASK}
    assert all(sorted(rows[ds][c]) == ids[ds] for ds in TASK for c in SOURCE)
    rng = np.random.default_rng(0)
    draw = {ds: rng.integers(0, len(ids[ds]), (N_BOOT, len(ids[ds]))) for ds in TASK}
    S = {ds: {c: np.array([score(rows[ds][c][i]) for i in ids[ds]]) for c in SOURCE} for ds in TASK}
    iou = {c: np.array([rows["refcoco"][c][i].get("iou") or 0.0 for i in ids["refcoco"]]) for c in SOURCE}

    def ci(ds, x):
        lo, hi = 100 * np.quantile(x[draw[ds]].mean(1), [0.025, 0.975])
        return f"{100 * x.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"

    def pair(ds, a, b):
        x = S[ds][a] - S[ds][b]
        up, down = int((x > 0).sum()), int((x < 0).sum())
        return f"{ci(ds, x)} | {up} / {down} | {mcnemar_exact(up, down):.2g}"

    md = ["# E019 exploratory follow-ups (not pre-registered; decide nothing)", "",
          "100 RefCOCO and 100 TextVQA items, Qwen3-VL-4B-Thinking. Every pruned condition gives the model about 25 % of the",
          "image tokens. p values are exact sign tests and are not adjusted for the number of comparisons.", "",
          "## A. Five ways to spend the same 25 %", "",
          "| condition | RefCOCO | minus Full [95 % CI] | TextVQA | minus Full [95 % CI] |", "|---|---|---|---|---|"]
    for c in ("full", "fastv", "random", "divprune", "divprune-k0", "downsample"):
        cells = []
        for ds in TASK:
            cells += [f"{100 * S[ds][c].mean():.1f}", "" if c == "full" else ci(ds, S[ds][c] - S[ds]["full"])]
        md.append(f"| {c} | " + " | ".join(cells) + " |")
    md += ["", "| task | comparison | points [95 % CI] | items better / worse | p |", "|---|---|---|---|---|"]
    for ds, name in TASK.items():
        for a, b in (("divprune", "random"), ("downsample", "random"), ("downsample", "divprune"),
                     ("divprune", "divprune-k0"), ("downsample", "fastv-rerun"), ("divprune", "fastv-rerun")):
            md.append(f"| {name} | {a} − {b} | {pair(ds, a, b)} |")

    md += ["", "## B. RefCOCO with a stricter box overlap", "",
           "| condition | IoU ≥ 0.3 | IoU ≥ 0.5 (the metric) | IoU ≥ 0.7 | mean IoU |", "|---|---|---|---|---|"]
    for c in ("full", "fastv", "random", "divprune", "divprune-k0", "downsample"):
        md.append(f"| {c} | " + " | ".join(f"{100 * (iou[c] >= t).mean():.0f}" for t in (0.3, 0.5, 0.7))
                  + f" | {iou[c].mean():.3f} |")
    md.append("")
    for a, b in (("downsample", "divprune"), ("downsample", "fastv"), ("divprune", "fastv"), ("divprune", "random"),
                 ("downsample", "full")):
        d = (iou[a] >= 0.7).astype(float) - (iou[b] >= 0.7)
        md.append(f"- At IoU ≥ 0.7, {a} − {b}: {ci('refcoco', d)} points.")

    md += ["", "## C. Task by method (RefCOCO difference minus TextVQA difference, points)", "",
           "| comparison | value [95 % CI] |", "|---|---|"]
    for a, b in (("downsample", "fastv"), ("divprune", "fastv"), ("fastv", "full"), ("downsample", "full"),
                 ("divprune", "full"), ("random", "full")):
        x, y = S["refcoco"][a] - S["refcoco"][b], S["textvqa"][a] - S["textvqa"][b]
        lo, hi = 100 * np.quantile(x[draw["refcoco"]].mean(1) - y[draw["textvqa"]].mean(1), [0.025, 0.975])
        md.append(f"| {a} − {b} | {100 * (x.mean() - y.mean()):+.1f} [{lo:+.1f}, {hi:+.1f}] |")

    md += ["", "## D. How firm the verdict is", "",
           "G20's two rules, applied to items drawn again with replacement. RefCOCO recovery must be at least 0.5 and TextVQA at",
           "least FastV − 3 points.", "",
           "| method | recovery [95 % CI] | draws with recovery ≥ 0.5 | draws within 3 points on TextVQA | draws that meet both |",
           "|---|---|---|---|---|"]
    bw, br = draw["refcoco"], draw["textvqa"]
    F, V = S["refcoco"]["full"], S["refcoco"]["fastv"]
    any_ok = np.zeros(N_BOOT, bool)
    for c in ("random", "divprune", "downsample"):
        M = S["refcoco"][c]
        rec = (M[bw].mean(1) - V[bw].mean(1)) / (F[bw].mean(1) - V[bw].mean(1))
        tol = 100 * (S["textvqa"][c] - S["textvqa"]["fastv"])[br].mean(1) >= -3
        if c != "random":
            any_ok |= (rec >= 0.5) & tol
        lo, hi = np.quantile(rec, [0.025, 0.975])
        md.append(f"| {c} | {(M.mean() - V.mean()) / (F.mean() - V.mean()):.2f} [{lo:.2f}, {hi:.2f}] | "
                  f"{100 * (rec >= 0.5).mean():.0f} % | {100 * tol.mean():.0f} % | {100 * ((rec >= 0.5) & tol).mean():.0f} % |")
    md += ["", (f"DivPrune or Downsample meets both rules in {100 * any_ok.mean():.0f} % of the draws. Random was not a method of the "
                "gate and is shown for scale.")]

    md += ["", "## E. Items solved by either of two runs (an upper bound, not a method)", "",
           "The best of two runs is higher than one run by luck alone, so FastV with its own rerun is the reference.", "",
           "| pair | RefCOCO | TextVQA |", "|---|---|---|"]
    for a, b in (("fastv", "fastv-rerun"), ("fastv", "random"), ("fastv", "downsample"), ("divprune", "downsample"),
                 ("full", "full-rerun")):
        md.append(f"| {a} or {b} | " + " | ".join(f"{100 * np.maximum(S[ds][a], S[ds][b]).mean():.1f}" for ds in TASK) + " |")

    area = []
    for i in ids["refcoco"]:
        g = rows["refcoco"]["full"][i]["gt_box_rel"]
        area.append((g[2] - g[0]) * (g[3] - g[1]) / 1e6)
    cut = np.quantile(area, [1 / 3, 2 / 3])
    group = np.digitize(area, cut)
    md += ["", "## F. RefCOCO by size of the gold box", "",
           (f"Thirds by share of the image (cuts at {cut[0]:.3f} and {cut[1]:.3f}), n = "
           + " / ".join(str(int((group == k).sum())) for k in range(3)) + "."), "",
           "| condition | small | middle | large |", "|---|---|---|---|"]
    for c in ("full", "fastv", "random", "divprune", "downsample"):
        md.append(f"| {c} | " + " | ".join(f"{100 * S['refcoco'][c][group == k].mean():.0f}" for k in range(3)) + " |")

    md += ["", "## G. Trace length", "",
           "| condition | task | median length ratio to Full | at least 2x longer | cap hits | items lost to Full | of them, cap hits |",
           "|---|---|---|---|---|---|---|"]
    for ds, name in TASK.items():
        for c in ("full-rerun", "fastv", "random", "divprune", "divprune-k0", "downsample"):
            ratio = [rows[ds][c][i]["output_tokens"] / rows[ds]["full"][i]["output_tokens"] for i in ids[ds]]
            cap = np.array([bool(rows[ds][c][i]["hit_cap"]) for i in ids[ds]])
            lost = S[ds][c] < S[ds]["full"]
            md.append(f"| {c} | {name} | {median(ratio):.2f} | {sum(r >= 2 for r in ratio)} | {cap.sum()} | {lost.sum()} | "
                      f"{(lost & cap).sum()} |")

    md += ["", "## H. TextVQA items where Downsample scores below FastV", "",
           "| item | most common gold | Downsample | FastV | Downsample hit the cap |", "|---|---|---|---|---|"]
    for i in ids["textvqa"]:
        d, f = rows["textvqa"]["downsample"][i], rows["textvqa"]["fastv"][i]
        if score(d) < score(f) - 1e-9:
            gold = max(sorted(set(d["gold"])), key=d["gold"].count).strip()
            md.append(f"| {i} | {gold} | {d['extracted_answer']} | {f['extracted_answer']} | {'yes' if d['hit_cap'] else ''} |")
    text = "\n".join(md) + "\n"
    (EXP / "E019-where-what-h3-selection/results/exploratory.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
