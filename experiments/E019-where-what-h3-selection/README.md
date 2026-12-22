# E019: Where vs what, G3 (H3): selection or budget?

- **Created:** 2026-12-17 · **Status:** ☐ pre-registered; thresholds from the human's plan · **Gate:** G20 (the plan's G3 (H3))
- **Design:** [research/where_vs_what_design.md](../../research/where_vs_what_design.md) · **Decision:** [0012](../../research/decisions/0012-where-vs-what.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tier:** gate only ([config.gate.yaml](config.gate.yaml)). On the server: `./ck smoke E019` (DivPrune and Downsample on 2 RefCOCO items: the projector path and the token ratio on the real model), then `./ck run E019`, then `./ck report E019`.

## Pre-registration (written 2026-12-17, before any run; do not edit afterwards)

**Question (H3).** Is the *where* loss caused by *which* tokens FastV keeps (selection) or by *how many*
(budget)?

**Runs** (8 conditions), Thinking, all four datasets:
- `divprune`: DivPrune's greedy max-min diversity set over the projector output, 25 %, masked as FastV masks;
- `downsample`: the image resized so the encoder emits about 25 % of the tokens, covering the whole image at
  lower resolution.

Full is read from E016; FastV from E017 (W1, R1) and E018 (W2, R2).

**Fixed protocol** (all five gates; [design](../../research/where_vs_what_design.md)):
- The same 100 seeded items per dataset in every condition. Greedy decoding, one seed. Thinking cap 8,192
  tokens; Instruct cap 512.
- Logged per item: output length, truncation (`hit_cap`), whether thinking finished (`think_closed`), whether
  an answer parsed, and the measured budget (`visible_visual_frac`).
- Stats: paired differences in points with bootstrap 95 % CIs, an exact sign/McNemar test, and Holm within the
  gate. The decision uses the point estimates, as the human's plan writes them.
- Thresholds are the human's (plan of 2026-12-17). They are not changed here.

**Decision rule (G20).**
- **Selection problem (pass)** if one method recovers ≥ **half** of FastV's loss on **both** W cells
  (recovery = (method − FastV) / (Full − FastV)), while staying within **3** points of FastV on **both** R
  cells (method ≥ FastV − 3).
- A W cell where FastV lost nothing gives no recovery.
- Otherwise: **budget**.
- Reported: each method's measured budget against FastV's; DivPrune's GT-box coverage; box diagnostics.

**On fail (budget).** "Where" needs dense detail everywhere, not smarter selection. The method direction becomes
coarse full-image context plus fine detail on demand (human).

**Unlocks.** The method direction (human): coverage-aware selection (selection) or coarse context + detail on demand (budget).

**Cost.** 8 conditions × 100 items: about 2–4 h.

## Amendment 1 (2026-12-22, the human's request; written before any E019 result reached the laptop)

The human's walkthrough on 2026-12-22 asked every where-vs-what gate from E016 on to filter by item, not by task.
E019 may already have run on the server. No result of it had been seen here when this was written.
- **Added, reported only:** the gate's analysis is repeated on the items where the image changes the answer.
  An item counts when it is right with the full image (score ≥ 0.5) and wrong with the gray one, in E016's
  runs of the same model and dataset. Its keys are `filtered/*`, and it is a section at the end of analysis.md.
  Recovery is computed on the kept items of each W cell, with the same formula.
- **Unchanged:** the conditions, the items run (all of them), the config, the decision rule, and `gate/*`. The
  gate is decided on all items, as pre-registered.
- **A bias to keep in mind when reading it:** Full is right on every kept item by construction, so a difference
  from Full there also holds Full's own run-to-run luck. Differences between two pruned conditions do not.
- `./ck analyze E019` adds the readout to runs already made, with no rerun.

## Amendment 2 (2026-12-22, delegated by the human, decision 0015; written before any E019 run)

G19 failed, and E018's on-fail rule leaves open whether this gate runs on W1 and R1 only. It does.
- **Runs (6, not 8):** `divprune`, `divprune-k0` and `downsample` on RefCOCO (W1) and TextVQA (R1). CountBenchQA and
  ChartQA are dropped.
- **Requires** G18 instead of G19. G19 stays failed.
- **Decision rule, same thresholds, fewer cells:** selection if `divprune` or `downsample` recovers >= half of FastV's
  loss on W1 while staying within 3 points of FastV on R1. Otherwise budget.
- **`divprune-k0` is reported only.** It hides the dropped tokens in every layer, DivPrune's published placement, and
  so matches Downsample's budget over all layers better than the layer-2 arms do. It cannot make the gate pass.
- **What a pass means:** a claim about RefCOCO, not about "where" in general.
- **If E023 puts the 3-point tolerance inside the noise,** report R1 with its CI and call the verdict unresolved.
- **Cost:** about 1-2 h.

## Runs

| Date | Conditions | Commit | Result |
|---|---|---|---|

## Results

## Gate decision
