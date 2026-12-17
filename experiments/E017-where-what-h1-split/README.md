# E017: Where vs what, G1 (H1): does the split replicate in the thinking model?

- **Created:** 2026-12-17 · **Status:** ☐ pre-registered; thresholds from the human's plan · **Gate:** G18 (the plan's G1 (H1))
- **Design:** [research/where_vs_what_design.md](../../research/where_vs_what_design.md) · **Decision:** [0012](../../research/decisions/0012-where-vs-what.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tier:** gate only ([config.gate.yaml](config.gate.yaml)). On the server: `./ck run E017`, then `./ck report E017`.

## Pre-registration (written 2026-12-17, before any run; do not edit afterwards)

**Question (H1).** In Qwen3-VL-4B-Thinking, does FastV at 25 % keep *what* (R1 TextVQA) but lose *where*
(W1 RefCOCO), as it did in test 2 on Qwen2.5-VL-7B (TextVQA 77.8 vs 76.4; RefCOCO 40.6 vs 90.2)?

**Runs** (4 conditions): `t-refcoco-random`, `t-refcoco-fastv`, `t-textvqa-random`, `t-textvqa-fastv`, all at
keep ratio 0.25 from layer 2.
- Random: a uniform random kept set, fixed per item, masked exactly as FastV masks. It is the budget-only control.
- Full is read from E016 (not rerun).

**Fixed protocol** (all five gates; [design](../../research/where_vs_what_design.md)):
- The same 100 seeded items per dataset in every condition. Greedy decoding, one seed. Thinking cap 8,192
  tokens; Instruct cap 512.
- Logged per item: output length, truncation (`hit_cap`), whether thinking finished (`think_closed`), whether
  an answer parsed, and the measured budget (`visible_visual_frac`).
- Stats: paired differences in points with bootstrap 95 % CIs, an exact sign/McNemar test, and Holm within the
  gate. The decision uses the point estimates, as the human's plan writes them.
- Thresholds are the human's (plan of 2026-12-17). They are not changed here.

**Decision rule (G18).**
- **H1 holds (pass)** if FastV − Full ≤ **−15** points on W1 **and** ≥ **−3** points on R1.
- If the W1 loss is **< 10** points (FastV − Full > −10): the split was Qwen2.5-VL-specific. Stop and write it
  up as a negative result (human).
- Otherwise: **borderline**. The plan allows a 50 % budget run only in this case (human).
- Reported: Random's Δ on W1 and R1; FastV − Random on W1; the box diagnostics against Full (IoU, area ratio,
  edge shifts by thirds); the kept-token coverage of the GT box (interior vs border ring).

**On fail.** Negative: record it, and stop this line (human). Borderline: the human decides on the 50 % budget.

**Unlocks.** G19 (E018).

**Cost.** 4 conditions × 100 items: about 1–2 h (re-estimated by G17).

## Runs

| Date | Conditions | Commit | Result |
|---|---|---|---|

## Results

## Gate decision
