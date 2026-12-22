# E020: Where vs what, G4 (H4): does restoration fix *where*?

- **Created:** 2026-12-17 · **Status:** ☐ pre-registered; thresholds from the human's plan · **Gate:** G21 (the plan's G4 (H4))
- **Design:** [research/where_vs_what_design.md](../../research/where_vs_what_design.md) · **Decision:** [0012](../../research/decisions/0012-where-vs-what.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tier:** gate only ([config.gate.yaml](config.gate.yaml)). On the server: `./ck run E020`, then `./ck report E020`.

## Pre-registration (written 2026-12-17, before any run; do not edit afterwards)

**Question (H4).** Does DSTP's decode-time restoration recover *where* (W2 CountBenchQA) when its budget is
matched?

**Runs** (4 conditions), Thinking:
- `t-{countbench,chartqa}-dstp`: DSTP on FastV 25 %, E010's settings (τ 0.75, window 20, signal at layer 1);
- `t-{countbench,chartqa}-fastv-matched`: FastV at DSTP's **measured** mean visible share. It starts after its
  DSTP run.

**Fixed protocol** (all five gates; [design](../../research/where_vs_what_design.md)):
- The same 100 seeded items per dataset in every condition. Greedy decoding, one seed. Thinking cap 8,192
  tokens; Instruct cap 512.
- Logged per item: output length, truncation (`hit_cap`), whether thinking finished (`think_closed`), whether
  an answer parsed, and the measured budget (`visible_visual_frac`).
- Stats: paired differences in points with bootstrap 95 % CIs, an exact sign/McNemar test, and Holm within the
  gate. The decision uses the point estimates, as the human's plan writes them.
- Thresholds are the human's (plan of 2026-12-17). They are not changed here.

**Decision rule (G21).**
- **Restoration fixes *where* (pass)** if DSTP's gain over the budget-matched FastV on W2 is ≥ **3** points.
- Below that, it does not.
- R2's gain and the mean number of triggers per trace are reported.

**On fail.** Consistent with the blind-trigger finding (G11, G12): trigger design becomes part of the method.

**Unlocks.** If it fixes: a study of when restoration fires on W2 traces.

**Cost.** 400 generations: about 1–2 h.

## Amendment 1 (2026-12-22, the human's request; written before any E020 result reached the laptop)

The human's walkthrough on 2026-12-22 asked every where-vs-what gate from E016 on to filter by item, not by task.
E020 may already have run on the server. No result of it had been seen here when this was written.
- **Added, reported only:** the gate's analysis is repeated on the items where the image changes the answer.
  An item counts when it is right with the full image (score ≥ 0.5) and wrong with the gray one, in E016's
  runs of the same model and dataset. Its keys are `filtered/*`, and it is a section at the end of analysis.md.
  It needs E016's Thinking CountBench and ChartQA runs, which the analysis finds in `runs/E016-where-what-floor` (the default; `gate.item_filter.source` overrides it).
- **Unchanged:** the conditions, the items run (all of them), the config, the decision rule, and `gate/*`. The
  gate is decided on all items, as pre-registered.
- **A bias to keep in mind when reading it:** Full is right on every kept item by construction, so a difference
  from Full there also holds Full's own run-to-run luck. Differences between two pruned conditions do not.
- `./ck analyze E020` adds the readout to runs already made, with no rerun.

## Amendment 2 (2026-12-22, code correction; no E020 result has reached the laptop)

DSTP's re-selection now follows Eq. 6 of the paper: the retained and the reserved tokens are softmaxed
separately (`reselect: per_set` in the config;
[decisions/0008](../../research/decisions/0008-pruning-faithfulness-gates.md), Correction). Before this, the code
used one softmax over all visual tokens. Conditions, items and the decision rule are unchanged.

**Not run (2026-12-22, decision 0015):** G19 failed, so the W2/R2 split this gate builds on is not there.

## Runs

| Date | Conditions | Commit | Result |
|---|---|---|---|

## Results

## Gate decision
