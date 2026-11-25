# 0007: Pivot to an analysis and faithfulness paper; pause the paging work

- **Date:** 2026-11-26
- **Status:** accepted (direction); the experiment plan awaits the human's approval

## Context
The human judged (2026-11-24) that pooled-KV paging plus its cache engineering is not enough for an
ICML or ACL paper. Close work already claims the broad idea:
- DSTP (arXiv 2604.12358) claims that relevant visual information shifts during decoding and
  re-admits tokens.
- ViMoD claims coarse-to-fine recall on Qwen3-VL-4B.
- G5 round 0 showed the systems side is not yet efficient either.

A literature check (2026-11-26) found that the papers read measure attention, not causal reliance per
decoding step, and none uses ground-truth evidence regions.

## Options considered
1. **Keep paging, add stronger baselines.** Remains incremental over DSTP and ViMoD.
2. **Analysis paper on causal reliance during decoding** (the human's choice): RQ1–RQ3 in
   [overview.md](../overview.md). Reuses the capture, simulation, loader and tracking code.

## Decision
Option 2. Target an analysis and faithfulness paper (ACL / EMNLP style). The paging gates G2–G5 and
G7 are paused, not failed; their code stays. G6 (reference accuracy) continues. The new plan is in
[experiment_design_analysis.md](../experiment_design_analysis.md): gates G8–G10, experiments
E007–E008, then E009.

## Consequences
- `research/overview.md` is rewritten; the paging overview is in `research/archive/`. `method.md`
  describes the paged cache, which is now a tool, not the contribution.
- Literature claims must come from primary sources. One paper on the human's list was found withdrawn
  (arXiv 2605.22902); several venues on the list are unconfirmed.
- Systems work (G5 round 1, real offload) is deferred: "we'll do the rest later".
