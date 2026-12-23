# E024: Protect the opening of the trace: first free-generation check

- **Created:** 2026-12-23 · **Status:** ☐ pre-registered · **Gate:** G25 · **Unlocks:** E025 (G26), E026 (G27)
- **Design:** the agent's, delegated by the human ([decisions/0016](../../research/decisions/0016-protect-the-opening.md)).
  The thresholds are first proposals and no E024 result existed when they were written.

## Pre-registration (written 2026-12-23, before any run)

**Question.** In free generation, does showing the whole image to the prompt and the first 256 steps, and FastV's third
of it after that, beat FastV at the same average visible budget?

**Why.** On replayed traces (E015) this schedule removed 80 % of FastV's departure from the full model. FastV at DSTP's
budget (0.361) removed 12 %. That was a replay, the budgets differed, and part of the gain holds by construction. G16
failed, so its rule left this test to the human.

**Hypothesis.** The schedule solves more problems, because the image's effect is largest in the first 256 steps.

- **Sample.** E010's 100 dev problems, Vision Dominant. Qwen3-VL-4B-Thinking, greedy, 8,192-token cap.
- **Conditions.** `sched256`, then `fastv-matched`: FastV at the mean visible share measured on `sched256` (about 0.42).
- **Fixed in advance.** 256 steps, from E015's B4. No other length is tried here.
- **Pass (G25).** `sched256` − `fastv-matched` ≥ 3 points, and their visible budgets are within 0.01.
  - The difference has a standard error of about 4 to 5 points here. A true gain of 8 passes about 85 % of the time and
    a true gain of 0 about 25 %. The gate only screens. E025 decides.
- **On fail.** No other length or threshold is tried. The paper reports the failed transfer from replay to free
  generation, and E025 runs only `full fastv33 dstp`, for the estimates it also serves (E025's README).
- **Limits.** The schedule also leaves the prompt unpruned. E025's `prompt-matched` separates the two.
- **Cost.** About 9 h (2 conditions, one after the other, 100 problems at about 160 s each).

## Amendment 1 (2026-12-23, before any run)

- **Scorer.** MathVerse answers are scored by rule, version 2 (`src/cuekeep/eval/mathverse_scoring.py`). Version 1 marked many correct free form answers wrong, for example 113.1 against the gold "Area =113.1 cm^2". On E013's saved outputs version 2 accepts 68 more of 583 answers and rejects none it had accepted. All 68 state the gold value.
- **Pins.** The model and MathVerse revisions are fixed in the config.
- **Logging.** Each step's attention on the image, DSTP score and entropy at layers 1, 18 and 35, without changing any output.

## Amendment 2 (2026-12-23, before any run): scorer version 3

MathVerse answers are scored with version 3 of the rules and not version 2 ([decision 0017](../../research/decisions/0017-mathverse-scorer-v3.md)).
It fixes nine verdicts found wrong by reading E013's answers. On E013's saved outputs only those nine verdicts change.
The pass rules and thresholds are unchanged.

## Runs

| Date | Conditions | Run | Notes |
|---|---|---|---|

## Results

## Gate decision
Not decided.
