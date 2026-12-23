# E021: early image cutoffs and the detector's window

- **Question:** Q23. **Gate:** G22. **Requires:** G14. **Pre-registered:** 2026-12-22, before any E021 run.
- **Comes from:** the human's to-do (2026-12-22), and G15's result: DSTP's score did not react when the image was
  hidden (AUROC 0.507; its trigger fired on 82 % of masked and unmasked traces alike), at cutoffs from 25 % of the
  trace on. E013 found that those cutoffs barely change answers (13-16 %, near the 13 % rerun noise). So G15 could
  not tell "the score is blind to the image" from "there was nothing to see that late".

## Question
When the image is hidden early (λ = 2, 5, 10, 15 % of the trace), where E013 says it matters (65 % of answers
change at λ = 0), does the score's drop follow the answer-flip rate over λ, and with what window?

## Design
- New generations: the whole image hidden from t = floor(λ·T_ref), λ ∈ {0.02, 0.05, 0.10, 0.15}, E013's code and
  settings on the same 83 problems. λ = 0.25, 0.5, 0.75 and 0 are E013's runs.
- `sweep` (CPU): for every unit, each window W ∈ {8, 16, 32, 64, 128} and W_max = min(128, t) that fits before and
  after t in both the masked trace and E013's unmasked rerun. Within-trace comparisons only (Q26).
- Primary: DSTP's signal (rvis_cos/1) at W = 32.

## Pass rule (G22)
R_early = AUROC (masked vs unmasked response) pooled over λ ∈ {0.02, 0.05, 0.10}; R_late = over {0.5, 0.75};
flip gap = share of changed answers, early minus late.
- **no_gradient:** flip gap < 10 points (nothing to follow).
- **follows (pass):** R_early − R_late ≥ 0.10 and its 95 % CI (bootstrap over problems) above 0.
- **opposite:** ≤ −0.10 and the CI below 0.
- **flat:** |difference| < 0.05.
- **unclear:** otherwise. **incomplete:** fewer than 60 units in a pool.

Reported, not deciding: AUROC by (λ, W), the other signals, whether the response separates flipped from unflipped
answers per trace, and the correlation of AUROC with the flip rate over λ.

## On failure
`flat` with a flip gap: DSTP's trigger does not sense image need even where it is large; together with G15 this
closes the trigger question, and the paper reports it. `no_gradient`: the flip rates themselves are the result.

## Limits
The unmasked rerun is a different trace from the masked one after t (Q26); the comparison is of changes within
each trace. 83 problems. With about 200 early and 130 late units, the standard error of R_early − R_late is
about 0.04-0.05: `follows` (0.10) is about two standard errors, and `flat` against `unclear` is not sharply decided.

## Cost
About 4 × 83 generations, ~5 GPU-hours (E013's time per condition).

## Amendment (2026-12-23, before any run)

- **Scorer.** MathVerse answers are scored by rule, version 2 (`src/cuekeep/eval/mathverse_scoring.py`). Version 1 marked many correct free form answers wrong, for example 113.1 against the gold "Area =113.1 cm^2". On E013's saved outputs version 2 accepts 68 more of 583 answers and rejects none it had accepted. All 68 state the gold value.
- Reference answers from E010 and E013 are read again with the same scorer, so that "answer changed" compares like with like.
- **Pins.** The model and MathVerse revisions are fixed in the config.

## Amendment 2 (2026-12-23, before any run): scorer version 3

MathVerse answers are scored with version 3 of the rules and not version 2 ([decision 0017](../../research/decisions/0017-mathverse-scorer-v3.md)).
It fixes nine verdicts found wrong by reading E013's answers. On E013's saved outputs only those nine verdicts change.
The pass rules and thresholds are unchanged.

## Runs
| date | condition | run directory | commit | result |
|---|---|---|---|---|

## Gate decision
Not decided.
