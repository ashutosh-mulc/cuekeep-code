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
| 2026-12-23 | all ten, 100 items each | `runs/E023-where-what-noise-floor/<condition>` | `5303164` with local changes | curated in `results/` |

The first four starts failed because the server's Hugging Face libraries were in offline mode. No item had run by then.
`t-refcoco-fastv-rerun` crashed once at item 50 (the memory problem in E019's README) and resumed. Same GPU model, torch,
weights, items and prompts as E016 and E017, on another host.

## Results

Tables: [results/analysis.md](results/analysis.md). Audit: [results/audit.md](results/audit.md), 1,000 of 1,000 items
rescore to the stored score. The committed analysis, rerun here, gives the server's values exactly.

| Rerun against first run | score change, points | items whose score changed | 95 % band of a paired difference |
|---|---|---|---|
| Thinking Full: RefCOCO / TextVQA / CountBench / ChartQA | 0.0 / 0.0 / −4.0 / −3.0 | 2 / 0 / 4 / 3 | 2.8 / 0.0 / 3.9 / 3.4 |
| Thinking FastV: RefCOCO / TextVQA | +1.0 / +0.9 | 1 / 1 | 2.0 / 1.8 |
| Instruct Full: RefCOCO / TextVQA / CountBench / ChartQA | 0.0 / −0.7 / 0.0 / 0.0 | 0 / 1 / 0 / 0 | 0.0 / 1.4 / 0.0 / 0.0 |

All ten thresholds are above their band. The smallest margin is the 3-point TextVQA tolerance, against a band of 1.2.

**Exploratory** ([exploratory.py](exploratory.py), [results/exploratory.md](results/exploratory.md); decided after the data):
- **The noise is in the long traces.** Of the 431 Thinking items whose first trace was under 200 tokens, none changed score.
  Of the 65 at 500 tokens or more, 9 did (13.8 %) and only 6 % gave the same text.
- **Five of the 12 changed items** reached the 8,192-token cap in one run and not in the other.
- **H1 repeats on fresh runs of both sides:** FastV − Full is −26.0 [−36.0, −17.0] on RefCOCO and +1.4 [−2.8, 5.6] on TextVQA
  (first runs −27.0 and +0.5). G19's quantity is +4.0 with the new Full runs (first +3.0), so its verdict is the same.

## Gate decision
**G24 PASSED** (2026-12-24): `above_noise`. G17, G18 and G19 keep their decisions, without the noise caveat of review
finding F3.

## Conclusion
- On these short tasks a difference of about 4 points or more is not rerun noise.
- **This does not make a 3-point rule safe.** The gate measures reruns of the same items. Drawing other items moves the
  same TextVQA differences by about ±5 to 7 points (their 95 % CIs), which is the larger uncertainty.
- **It does not carry over to MathVerse,** where traces run past 2,000 tokens. There, 3 of 83 correctness verdicts changed between
  G11's Full and E013's rerun (stored scorer version 1, two torch builds). At 100 items that is a band of about ±3.7 points, wider than G25's
  3-point rule. Recompute it after the rescoring step on the server.
- A band of 0.0 means that no change was seen in 100 items, not that none is possible.
