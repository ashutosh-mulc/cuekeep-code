# 0009: Drop the paging and inference-optimisation experiments; focus on visual reliance and DSTP's detector

- **Date:** 2026-12-03
- **Status:** accepted (the human's direction)

## Context
[0007](0007-pivot-to-analysis-paper.md) paused the paging gates and kept G6. The human said on 2026-12-03
that the project is not pursuing paging or inference optimisation. The questions now are:
1. Does the thinking trace actually need the visual tokens, and when? This is analysis of the attention
   and of causal reliance during decoding.
2. Is DSTP's decode-time detection (its attention-similarity trigger) robust?

The results so far ([results.md](../results.md)):
- **G5 (E005)** failed in round 0.
- **G3 (E003)** was marginal in six runs, with spread between runs as large as the effect.
- **G11 (E010)** passed exactly on its threshold. FastV and DSTP cost 15 and 10 points on MathVerse
  Vision Dominant.

## Options considered
1. **Keep the paging gates paused** (as in 0007). This leaves gates in the ledger that will never run.
2. **Drop them** (the human's choice). The code stays and nothing is deleted. The gates stay `pending`,
   with a note, because a waiver would wrongly mark their downstream work as unlocked.

## Decision
The following are not run:
- E001 (G2), E004 (G4) and E005 round 1 (G5 stays `failed`, round 0);
- E006 (G7) and E002 (G6).

The human named "6, 7"; this record reads that as gates G6 and G7, which are the full-model reference
benchmark and the accuracy-versus-memory pilot. E003 (G3) is not decided. Its six runs are recorded as
data, because attention shift during decoding is DSTP's premise.

The active work is:
- G12 (E011), then G13 (E012), as built.
- Next, after G13:
  - an analysis of DSTP's detector, from the trigger records of E010 and E011 and the per-step logs of E012;
  - G8 and G9 (E007, attention vs causal reliance per decoding step), which are not built yet.

## Consequences
- [SERVER_CHECKLIST.md](../../SERVER_CHECKLIST.md) lists only G12 and G13. The per-step logs
  (`steps.jsonl.gz`) stay on the server for the DSTP analysis.
- There is no full-model reference on MathVista or ScreenSpot-Pro at official settings (G6). Every
  comparison uses a `full` condition run in the same harness, at the same 8,192 cap.
- Revisit this if a reviewer needs efficiency numbers, or if the analysis needs the paged cache as a tool.
