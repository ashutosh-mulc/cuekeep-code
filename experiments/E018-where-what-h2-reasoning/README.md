# E018: Where vs what, G2 (H2): does reasoning change the split?

- **Created:** 2026-12-17 · **Status:** ☐ pre-registered; thresholds from the human's plan · **Gate:** G19 (the plan's G2 (H2))
- **Design:** [research/where_vs_what_design.md](../../research/where_vs_what_design.md) · **Decision:** [0012](../../research/decisions/0012-where-vs-what.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tier:** gate only ([config.gate.yaml](config.gate.yaml)). On the server: `./ck run E018`, then `./ck report E018`.

## Pre-registration (written 2026-12-17, before any run; do not edit afterwards)

**Question (H2).** Does the split survive when the task adds reasoning on top of perception: W2 CountBenchQA
(count every instance) and R2 ChartQA (read values, then compute)? Does thinking rescue *where*, compared with
the Instruct model?

**Runs** (12 conditions):
- Thinking: `t-countbench-{random,fastv}`, `t-chartqa-{random,fastv}`;
- Instruct: `i-{refcoco,textvqa,countbench,chartqa}-{random,fastv}`.

All at keep ratio 0.25 from layer 2. Full and No image are read from E016.

**Fixed protocol** (all five gates; [design](../../research/where_vs_what_design.md)):
- The same 100 seeded items per dataset in every condition. Greedy decoding, one seed. Thinking cap 8,192
  tokens; Instruct cap 512.
- Logged per item: output length, truncation (`hit_cap`), whether thinking finished (`think_closed`), whether
  an answer parsed, and the measured budget (`visible_visual_frac`).
- Stats: paired differences in points with bootstrap 95 % CIs, an exact sign/McNemar test, and Holm within the
  gate. The decision uses the point estimates, as the human's plan writes them.
- Thresholds are the human's (plan of 2026-12-17). They are not changed here.

**Decision rule (G19).** Δ = FastV − Full, in points.
- **The split survives reasoning (pass)** if (ΔW2 − ΔR2) ≤ **−10** for Thinking.
- **Thinking rescues** if its W2 loss is ≥ **10** points smaller than Instruct's (paired per item: both
  models ran the same items). This is reported beside the verdict.
- W2 and R2 must be above G17's floor. If not, the verdict is `floor_failed` (backup: SpatialSense VQA, human).

**On fail.** The split does not generalise beyond W1/R1; the human decides whether G20 runs on W1/R1 only.

**Unlocks.** G20 (E019) and G21 (E020).

**Cost.** 400 Thinking and 800 Instruct generations: about 2–3 h.

## Amendment 1 (2026-12-22, the human's request; written before any E018 result reached the laptop)

The human's walkthrough on 2026-12-22 asked every where-vs-what gate from E016 on to filter by item, not by task.
E018 may already have run on the server. No result of it had been seen here when this was written.
- **Added, reported only:** the gate's analysis is repeated on the items where the image changes the answer.
  An item counts when it is right with the full image (score ≥ 0.5) and wrong with the gray one, in E016's
  runs of the same model and dataset. Its keys are `filtered/*`, and it is a section at the end of analysis.md.
  Thinking − Instruct comparisons use the items kept for both models. A task below G17's floor would still be reported on its kept items instead of being dropped (`floor_failed` stays the gate's verdict in that case).
- **Unchanged:** the conditions, the items run (all of them), the config, the decision rule, and `gate/*`. The
  gate is decided on all items, as pre-registered.
- **A bias to keep in mind when reading it:** Full is right on every kept item by construction, so a difference
  from Full there also holds Full's own run-to-run luck. Differences between two pruned conditions do not.
- `./ck analyze E018` adds the readout to runs already made, with no rerun.

## Runs

| Date | Conditions | Commit | Result |
|---|---|---|---|
| 2026-12-21/22 | 12 conditions (Thinking `countbench`, `chartqa`; Instruct all four; `fastv` and `random`) | `2a042e0` (dirty) | `results/` (curated from `runs/E018-where-what-h2-reasoning/`) |

## Results

Full − FastV/Random in points, n = 100 per cell, scorer version 2 (decision 0014; version 1 gives the same
verdict). Full is E016's run. Tables: [results/analysis_scorer_v2.md](results/analysis_scorer_v2.md)
(the server's version-1 original is [results/analysis.md](results/analysis.md)), audit:
[results/audit.md](results/audit.md).

| Cell | Model | Full | FastV 25 % | Random 25 % | FastV − Full [CI] | FastV − Random [CI] |
|---|---|---|---|---|---|---|
| W1 RefCOCO (E017) | Thinking | 88.0 | 61.0 | 69.0 | −27.0 [−37.0, −17.0] | −8.0 [−18.0, +2.0] |
| R1 TextVQA (E017) | Thinking | 77.0 | 77.5 | 56.9 | +0.5 [−4.2, +5.1] | +20.6 [+11.7, +29.6] |
| **W2 CountBench** | Thinking | 91.0 | 50.0 | 37.0 | **−41.0 [−51.0, −31.0]** | +13.0 [+2.0, +24.0] |
| **R2 ChartQA** | Thinking | 86.0 | 42.0 | 27.0 | **−44.0 [−55.0, −33.0]** | +15.0 [+5.0, +25.0] |
| W1 RefCOCO | Instruct | 87.0 | 56.0 | 71.0 | −31.0 [−41.0, −21.0] | −15.0 [−27.0, −4.0] |
| R1 TextVQA | Instruct | 84.4 | 80.4 | 68.7 | −4.0 [−9.1, +0.6] | +11.7 [+4.5, +19.4] |
| W2 CountBench | Instruct | 81.0 | 57.0 | 34.0 | −24.0 [−34.0, −14.0] | +23.0 [+14.0, +32.0] |
| R2 ChartQA | Instruct | 72.0 | 38.0 | 40.0 | −34.0 [−44.0, −24.0] | −2.0 [−12.0, +8.0] |

- **ΔW2 − ΔR2 (Thinking) = +3.0 [−11.0, +17.0]** (needs ≤ −10). Instruct's W2 loss − Thinking's = −17.0
  [−29.0, −5.0]: Thinking loses *more* than Instruct on counting.
- **On the items where the image changes the answer** (amendment 1): ΔW2 − ΔR2 = +12.3 [−2.9, +27.0]; same
  verdict.
- **Audit.** All 1,200 rows reproduce with the committed version-1 scorer. Every pruned item masked 34 layers at
  every generated token, visible share 0.244–0.257. Same ids as E016. Configs match `config.gate.yaml` except the
  recorded G18 override. The server's local changes are not in the archive.

**Exploratory (decided after the data; [exploratory.py](exploratory.py), [results/exploratory.md](results/exploratory.md)).**
- **ChartQA loops.** 28 of FastV's 100 Thinking traces and 29 of Random's hit the 8,192 cap (Full: 0). By G14's loop
  check (at least half of the 8-grams in the last 1,000 tokens repeat an earlier one), 27 of the 28 are loops and
  all 29 of Random's (re-reading chart values: "Wait, no…"). 24 of the 47 items FastV loses hit the cap. On the 72 items that finish, FastV still loses 27.8
  points (a conditional, selected subset). Instruct loses 34 with no loops.
- **Counting errors are undercounts.** Thinking: 45 of FastV's 50 wrong counts are too low (Random 56 of 63),
  against 4 of 9 for Full. Instruct: FastV 42 of 43.
- **FastV against random** ranks above it on reading and counting (R1, W2, R2 for Thinking), not on locating (W1).

## Gate decision

**G19 FAILED** (2026-12-22): `does_not_survive`, no rescue. The split does not generalise beyond W1/R1. **(human)**
decides whether G20 runs on W1/R1 only; G20 and G21 stay blocked.
