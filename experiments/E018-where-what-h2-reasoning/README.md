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

## Runs

| Date | Conditions | Commit | Result |
|---|---|---|---|

## Results

## Gate decision
