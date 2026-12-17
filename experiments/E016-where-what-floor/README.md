# E016: Where vs what, G0: the floor and the trace lengths

- **Created:** 2026-12-17 · **Status:** ☐ pre-registered; thresholds from the human's plan · **Gate:** G17 (the plan's G0)
- **Design:** [research/where_vs_what_design.md](../../research/where_vs_what_design.md) · **Decision:** [0012](../../research/decisions/0012-where-vs-what.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tier:** gate only ([config.gate.yaml](config.gate.yaml)). On the server: `./ck smoke E016` (3 items of six Full conditions on the real models: do the answers parse?), then `./ck run E016`, then `./ck report E016`.

## Pre-registration (written 2026-12-17, before any run; do not edit afterwards)

**Question.** Does each of the four tasks need the image at all? How long are the thinking traces on them?

**Why.** The floor protects the later gates. A task that is solvable without the image cannot show a pruning
loss. The trace lengths replace the plan's ~800-token guess in the later gates' cost estimates.

**Runs** (16 conditions, `<model>-<dataset>-<method>`):
- models: `t` = Qwen3-VL-4B-Thinking, `i` = Qwen3-VL-4B-Instruct;
- datasets: refcoco (W1), textvqa (R1), countbench (W2), chartqa (R2);
- methods: `full`, and `blank` (No image: a grey image of the same size).

**Fixed protocol** (all five gates; [design](../../research/where_vs_what_design.md)):
- The same 100 seeded items per dataset in every condition. Greedy decoding, one seed. Thinking cap 8,192
  tokens; Instruct cap 512.
- Logged per item: output length, truncation (`hit_cap`), whether thinking finished (`think_closed`), whether
  an answer parsed, and the measured budget (`visible_visual_frac`).
- Stats: paired differences in points with bootstrap 95 % CIs, an exact sign/McNemar test, and Holm within the
  gate. The decision uses the point estimates, as the human's plan writes them.
- Thresholds are the human's (plan of 2026-12-17). They are not changed here.

**Decision rule (G17).**
- Keep a dataset only if Thinking's Full − No image ≥ **20 points**. Instruct's floor is reported.
- **Pass:** W1 and R1 are kept (G18 needs them). The W2 and R2 keep flags are read again by G19.
- Also reported: per-condition trace statistics, and estimated hours for G18–G21 from Full's measured seconds
  per item (4 at a time).

**On fail.** W1 or R1 below the floor: G18 cannot run as planned (human). If W2 fails, the plan's backup is
SpatialSense VQA (its loader is not built yet).

**Unlocks.** G18 (E017).

**Cost.** 16 conditions × 100 items. About 2–5 h with 4 jobs on the shared H100 (800 Thinking traces at about 20 tokens/s per job; Instruct answers are short).

## Runs

| Date | Conditions | Commit | Result |
|---|---|---|---|

## Results

## Gate decision
