# 0018: drop ACL 2027, go deeper, and use at least two model families

- **Date:** 2026-12-23
- **Status:** accepted (the human).

## Context
Simulated ARR reviews put the draft at borderline Findings. A 12-day plan to broaden it for the 4 January deadline was
drawn up and rejected the same day as unrealistic.

## Decision
- No ACL 2027 submission. No new target venue yet.
- Work on something deeper and more robust, and do not just add breadth to the current findings.
- Every new experiment runs on at least two model families.
- No 32B-scale models unless they bring a large advantage.

## What the reviews taught us (for the next plan)
- One model and one pruner reads as a case study.
- Long greedy traces do not reproduce, so a timing claim needs more than one rerun.
- No cost (time, memory) was measured.
- Timing by step and layer is largely covered by arXiv 2611.28684.

## A lead, not a chosen thesis
Exploratory, on E013's saved traces (83 problems): FastV's measured MathVerse loss is 0, 12, 17 and 28 points at caps of
1,024, 2,048, 4,096 and 8,192 tokens. On E016 to E018's short tasks it barely moves with the cap.
Script: `research/analysis/cap_sweep_2026-12-23.py`.

## Consequences
The queued server round was planned for the ACL draft. It continues (the human, later on 2026-12-23): E015 `dstp`, E019
and E023 have run, E024 is running, and E025 and E026 follow when their gates release.
