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

## Amendment 1 (2026-12-30): a fair opening arm, and where the prompt's part sits

**When.** After GLM's Kaggle result was seen (arms `pp` to `none`), before Qwen's was, and before any run of the arms below. The
rules above and their readings stay as they are.

**Why: `po` has a flaw.** In `po` the prompt is pruned and the opening reads the whole image. But the dropped image tokens were
computed under the prompt's mask, which hides each of them even from itself. FastV never reads those tokens again, so in `pp` this does
no harm. In `po` the opening does read them. So `po` makes the opening look worse than it is, and R1 leans towards `prompt`.

**New arms.** The dropped image tokens are always computed with the whole image. Opening whole, FastV's third from step 256, as in `ww`.

| arm | kept image tokens computed with | question's words see | what it tests |
|---|---|---|---|
| `pc` | a third | a third | the pruned prompt, without the flaw. Replaces `po` |
| `pk` | a third | the whole image | only the kept image tokens lose the context of the dropped ones |
| `pq` | the whole image | a third | only the question's words are pruned |

**Readings,** from step 256, same intervals, margin (0.10 of FastV's KL) and validity checks as above:

| Reading | Rule |
|---|---|
| **R1c** | R1 with `pc` in place of `po`: (K(wp) − K(pc)) / K(pp). `opening`, `prompt` or `not_separated` |
| **R5** | (K(pk) − K(pq)) / K(pp). At least 0.10 with the CI above 0: `image_tokens`. At most −0.10 with the CI below 0: `question_words`. Else `not_separated`. If the pruned prompt costs nothing, that is K(pc) − K(ww) has a CI that reaches 0: `no_prompt_part` |

`pk` includes what the question's words pick up from poorer image tokens, so the two parts need not add up. R1c replaces R1 as the
answer to the question. R1 is still reported.

**What R5 can change.** `image_tokens`: a pruner should let the kept tokens read the whole image first, and the damage is not about what
the question absorbed. `question_words`: the known picture for short answers holds for long reasoning too. Neither is a method, and
neither changes a gate.

**Is it already known?** Checked on 2026-12-30 in the papers' own text, by search, so a miss is possible.
- arXiv 2607.12815: with the same generated text, image access while the question is read changes how much the answer needs the image
  later. This covers the general idea behind R1. It removes the image completely, on short synthetic and VQA tasks, without pruning.
- arXiv 2611.28684: removing the image early in generation hurts more than late. It covers when, not what the prompt leaves behind.
- arXiv 2503.13108, 2411.18620 and 2411.17491: image information moves into the question's words, for short answers. They predict
  `question_words`. 2503.13108 also finds that blocking attention among image tokens hardly changes such answers.
- None of them splits a pruned prompt into kept image tokens and question's words, or does it on long reasoning traces.

**Which run counts.** The server run has every arm and replays GLM's five problems that did not fit on the T4. Its readings are the ones
used, for both models. The Kaggle runs are reported beside it as a repeat on other hardware, with their own traces.

## Runs

| Date | Run | What | Status |
|---|---|---|---|
| 2026-12-26 | Kaggle `masked-replay-smoke` v1, `runs/E032-prompt-or-opening-replay/20261226-163228-kaggle-smoke` | smoke, earlier version of the script (sha256 of the uploaded text `d2b593f2`) | done in 12 min of T4 x2, no worker failed. Agreement with the trace 0.997 to 1.000 in float16, 0.990 and 0.998 in bfloat16. Null KL prints as 0.0000. Peak memory 10.5 GB (Qwen) and 11.8 GB (GLM) at up to 900 tokens, so longer traces are not tested. Speed 13.0 to 15.4 tokens/s (Qwen) and 10.2 (GLM) |
| 2026-12-29 | Kaggle `masked-replay-main` v1, `runs/E032-prompt-or-opening-replay/20261229-kaggle-qwen` | `qwen`, script sha256 `c7f8e564` (the repository file) | done in 3.5 hours. 72 of 80 problems. Eight ran out of memory on the T4. Curated in [results/kaggle](results/kaggle) |
| 2026-12-29 | Kaggle `masked-replay-second` v1, `runs/E032-prompt-or-opening-replay/20261229-kaggle-glm` | `glm`, same script | done in 2.3 hours. 35 of 40 problems. Five ran out of memory on the T4 (four at about 4,096 tokens, one with 4,636 image tokens). Curated in [results/kaggle](results/kaggle) |
| 2026-12-30 | Server, `./ck run E032` (`replay-qwen`, `replay-glm`) | registered settings, all arms and Amendment 1's. `run.py` and `cuekeep/analysis/replay_arms.py`, checked against the Kaggle script and against a plain rule on both tiny models. `./ck dryrun E032` passed on the laptop | built, not run |
| 2026-12-30 | Server, `./ck smoke E032`, `runs/E032-prompt-or-opening-replay/_smoke` | the real models, two problems for Qwen and one for GLM | every problem finished. Agreement with the trace 0.99951, 0.99941 and 1.0000 (as told by the user, the report itself is not read yet). `./ck` still said SMOKE FAILED, because the rows did not carry the condition's name and the checker looks for it. Only that label was missing: no measurement, setting or registered text changed. Fixed the same day in `run.py`, with a test |

Cost read from the smoke run before submitting: about 2.6 hours for Qwen (mean trace of 2,401 tokens on E013's development problems,
40 problems per GPU). GLM is 3 to 4 hours if its traces are as long, which is not measured. Each run stops itself at about 5 hours,
so the total stays below the 12 hours at which the plan says to ask.

## Results

### Kaggle runs (2026-12-30), the repeat on other hardware

Damage from step 256 on, as a share of FastV's. Files and all numbers: [results/kaggle/analysis.md](results/kaggle/analysis.md).

| | Qwen, 70 problems | GLM, 29 problems |
|---|---|---|
| prompt whole (`wp`) | 0.713 [0.648, 0.779] | 0.615 [0.555, 0.683] |
| opening whole (`po`, flawed) | 0.860 [0.796, 0.926] | 0.863 [0.739, 1.008] |
| both whole, the schedule (`ww`) | 0.485 [0.412, 0.555] | 0.394 [0.315, 0.467] |
| R1, opening minus prompt | −0.147 [−0.237, −0.055], `prompt` | −0.248 [−0.408, −0.098], not used |
| R2, opening minus a later window | 0.125 [0.058, 0.205], `opening_special` | 0.149 [0.047, 0.266], not used |
| R3, a random third over FastV's third | 1.065 [0.915, 1.281], `unclear` | 0.992 [0.805, 1.234], not used |

- **Validity.** Qwen passes every check, with 8 of 80 problems failed, which is exactly the 10 % allowed. GLM has 5 of 40 failed, over the limit,
  so its readings are not used. By the rule for "general" no reading holds for both models.
- **What Qwen shows.** Leaving the prompt whole removes 29 % of FastV's later damage, although every generated token still sees only a third.
  This does not depend on the flawed arm.
- **What it does not show.** That the prompt matters more than the opening. `po` makes the opening look worse (Amendment 1). The server run with `pc` decides.
- **What failed.** All 13 failures are out of memory on a 16 GB card. That selects against long traces and large images, so these numbers
  lean towards the easier part of the sample. The server run has no such limit.
