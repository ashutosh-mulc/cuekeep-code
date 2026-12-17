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

## Runs

| Date | Conditions | Commit | Result |
|---|---|---|---|

## Results

## Gate decision
