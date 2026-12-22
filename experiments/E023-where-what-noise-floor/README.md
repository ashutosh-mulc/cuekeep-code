# E023: where-vs-what noise floor

- **Question:** open question Q26 (greedy reruns on the server do not reproduce each other).
- **Gate:** G24. **Requires:** G17. **Pre-registered:** 2026-12-22, before any E023 run.
- **Why:** review finding F3 (2026-12-22). E013 saw 13 % of answers change when a Full run was simply repeated.
  The where-vs-what thresholds of 3, 10 and 15 points were set without a measured noise floor, and E016's smoke
  check (18 of 18 answers) was too small to set one.

## Design
Ten conditions that repeat E016 / E017 exactly, in new folders, on the same 100 items with the same weights
(revisions pinned in the config): Full for both models on all four datasets, and Thinking FastV 25 % on RefCOCO
and TextVQA. No new method and no tuning.

For each pair the analysis reports the difference of means, the share of items whose score or answer changed,
and the standard deviation that rerun noise alone gives a paired difference of means (items held fixed). A run of
a condition adds half of its pair's variance to a paired difference. A condition without a rerun borrows its
cell's Full.

## Pass rule (G24)
Every threshold listed under `gate.checks` exceeds 1.96 × the noise standard deviation of the statistic it reads.
Threshold inside the band: it goes to the human before that gate is decided. For G17 and G18, already decided,
it is reported as a caveat on the decision; neither is reopened.

## Amendment 1 (2026-12-22, delegated by the human, decision 0015; written before any E023 run)
The checks for G20 on ChartQA and for G21 are removed, because E019 no longer runs on ChartQA and E020 is not run.
The ten conditions, the band and every other check are unchanged.

## Limits
One rerun per condition estimates a standard deviation roughly (about ±15 % at n = 100 changed items; much worse if
few items change). It measures run-to-run noise only, not the sampling of items.

## Cost
About 3 GPU-hours (E016 / E017 generation times).

## Also used by
The item-level filter reads Full from `<model>-<dataset>-full-rerun` when it exists, so items are chosen on one
run and measured on another (review finding F7).

## Runs
| date | condition | run directory | commit | result |
|---|---|---|---|---|

## Gate decision
Not decided.
