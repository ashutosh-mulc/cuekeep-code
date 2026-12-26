# E032: Prompt or opening? What later reasoning inherits (teacher-forced replay)

- **Created:** 2026-12-26 · **Status:** ☐ pre-registered, not run · **Gate:** none. Exploratory: it decides no gate and changes no registered rule
- **Provenance:** [provenance.yaml](provenance.yaml) · **Design it supports:** [experiment_design_case.md](../../research/experiment_design_case.md)
- **Where it runs:** Kaggle, T4 x2, as a private script ([replay.py](replay.py)), so the server stays free. It does not go through `./ck`.

## Pre-registration (written 2026-12-26, before any Kaggle run; do not edit afterwards)

**Question.** After step 256 the schedule (`sched256`) and FastV show the model the same third of the image. Yet on
E015's traces, with the same text, the schedule does about half as much damage there. So something written into the
early tokens carries over. Is it the prompt, which FastV prunes and the schedule does not, or the first 256 steps?

**Why now.** E025 answers this for accuracy, but its two causes may come out as "not separated". A replay has no
rerun noise, needs few problems, and shows where in the trace the damage sits. It can explain E025's result. It
cannot replace it.

**Already seen when this was written** (dev problems, `laptop_analysis.py`, exploratory):
- After step 256 the schedule's KL is 0.48 [0.41, 0.55] of FastV's (steps 256 to 1,023) and 0.50 [0.41, 0.59] (from 1,024).
- After step 256, no image at all costs about four times the KL of keeping a third.
- FastV's KL separates the answers it loses from those it keeps (AUC 0.78, 19 of 47). Steps 64 to 255 alone do so best (0.88).
- No E025 result has been seen.

**Hypothesis.** The opening carries more of it than the prompt, and a later window of 256 steps does not replace it.

### Design

- **Problems.** MathVerse Vision Dominant, the first problems of the development split: 80 for Qwen3-VL-4B-Thinking and
  40 for GLM-4.1V-9B-Thinking. None of E025's 300 test problems is used.
- **Traces.** Each model writes its own trace with the whole image, greedy, at most 4,096 tokens, then replays it.
- **Precision.** float16, since the T4 has no fast bfloat16. All arms share it. The smoke run checks it.
- **Arms.** "Third" is FastV's kept set (keep 0.333, ranked in layer 1, hidden from layer 2 on). E = 256.

| arm | prompt | steps 0 to 255 | steps 256 to 511 | from step 512 |
|---|---|---|---|---|
| `pp` (FastV) | third | third | third | third |
| `wp` | whole | third | third | third |
| `po` | third | whole | third | third |
| `ww` (`sched256`) | whole | whole | third | third |
| `late` | whole | third | whole | third |
| `rand0`, `rand1` | whole | whole | random third | random third |
| `none` | whole | whole | no image, all layers | no image, all layers |
| `null` | whole, through the masked kernel (round-off floor) | | | |

- **Measure.** K(arm) = sum over problems of the mean KL(unmasked, masked) over thinking steps from 256 on, or from 512 on.
  On those steps `pp`, `wp`, `po` and `ww` hide exactly the same tokens, so they differ only in what the earlier tokens saw.
- **Confidence intervals.** 4,000 resamples of the problems, seed 0.

### Readings (computed by `analyze.py`, for each model)

| Reading | Rule |
|---|---|
| **Valid** | at least 50 problems for Qwen and 25 for GLM whose thinking reaches step 320 (576 for R2). At most 10 % of the problems failed (out of memory, or a value that is not finite). Mean agreement with the trace's own tokens at least 0.98. K(null) at most 0.10 of K(ww). For Qwen also K(ww)/K(pp) between 0.3 and 0.7, near E015's value. If one fails, the readings below are not used |
| **R1** | gain of the opening alone, 1 − K(po)/K(pp), minus gain of the prompt alone, 1 − K(wp)/K(pp), from step 256. At least 0.10 with the CI above 0: `opening`. At most −0.10 with the CI below 0: `prompt`. Else `not_separated` |
| **R2** | from step 512: gain of the opening, 1 − K(ww)/K(wp), minus gain of the later window, 1 − K(late)/K(wp). Same thresholds: `opening_special`, `later_window_better`, else `not_separated`. The later window is nearer to the steps measured, which favours it |
| **R3** | mean of K(rand0) and K(rand1) over K(ww), from step 256. At least 1.10 with the CI above 1: `choice_matters`. CI inside 0.90 to 1.10: `any_third_does`. Else `unclear` |
| **R4** | K(none)/K(ww), from step 256, reported only |

A reading is called general only if both models give it.

**How to read R1.**
- `opening` means that the opening carries more, not that the prompt carries nothing. The gain of each alone is always printed.
- The opening sits directly before the steps measured and the prompt does not, which favours `opening`. R1 is therefore also
  reported from step 512, where that advantage is smaller.
- `not_separated` covers two opposite cases, "either one is enough" and "only both together". The single gains tell them apart.
- The trace was written with the whole image, and every arm reads its words. So R1 measures what the early tokens' internal
  states carry **beyond their words**. It cannot confirm or refute E025's D1, which lets the words change.

**What it changes.** Nothing by itself. It is evidence on the mechanism for E025's result, and it says which arms of the
proposed E033 (why the opening) are worth server time. Server runs and gates are decided by their own rules.

**Does not test.** Accuracy, since the text is fixed and the model cannot recover or go wrong by itself. Other
benchmarks. Budgets: `po`, `ww` and `late` show more of the image than `pp`, and only the steps after are compared.

### Cost (estimate)

About 3 hours of a T4 x2 session for Qwen and 5 for GLM, of the 30 hours a week. The smoke run measures it first.
**Stop and ask** if the smoke run points to more than 12 hours in total.

### How it is run

The settings of each run are in `replay.py` (`RUNS`). On Kaggle one line goes above the script to pick one of `smoke`, `qwen` and
`glm`: `import os; os.environ["REPLAY_RUN"] = "glm"`. The script prints its own SHA-256 without that line, so the hash is the
repository file's. A problem that fails is logged in `failed_*.jsonl` and skipped. A smoke run of an earlier version of the script
was submitted on 2026-12-26 (same masking and measures, without the skipping).

## Runs

| Date | Run | What | Status |
|---|---|---|---|

## Results

_None yet._
