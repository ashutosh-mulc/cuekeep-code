# E024: Protect the opening of the trace: first free-generation check

- **Created:** 2026-12-23 · **Status:** ✓ G25 passed (`go`), 2026-12-24 · **Gate:** G25 · **Unlocks:** E025 (G26), E026 (G27)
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
| 2026-12-23 | `sched256`, then `fastv-matched`, 100 problems each | `runs/E024-protect-the-opening-gate/<condition>` | commits `5303164` and `8255aaf` with local changes; only the scorer and docs differ between them. Curated in `results/` |

## Results

Tables: [results/analysis.md](results/analysis.md). Audit and follow-ups: [results/exploratory.md](results/exploratory.md).

| | `sched256` | `fastv-matched` |
|---|---|---|
| accuracy % [95 % CI] | 69.0 [59.4, 77.2] | 55.0 [45.2, 64.4] |
| traces finished within 8,192 | 87 | 82 |
| mean / median tokens | 3649 / 2835 | 3974 / 2926 |
| visible image share | 0.419 | 0.418 |

- **Difference:** +14.0 points [4.0, 24.0], 20 gained and 6 lost, McNemar p 0.0094. Budgets differ by 0.0008.
- **By cap** (schedule − FastV): 0 at 1,024 tokens, +3 at 2,048, +9 at 4,096, +14 at 8,192.
- **Audit:** all 200 items rescore from their raw outputs. One `sched256` verdict changes from the run-time scorer to
  version 3. The schedule's rows all show 256 whole steps and then FastV's third.

**Exploratory** ([exploratory.py](exploratory.py), decided after the data):
- **Not only more finished traces.** On the 75 problems both finish, the schedule solves 58 and FastV 50. Of the net 14
  problems, 6 involve an unfinished trace and 8 are different answers from two finished traces. The analysis row marked
  `finished` (+5.0) is the difference in how many traces finish, not accuracy among finished ones.
- **The budget match does not favour the schedule.** Counted per generated token it saw less of the image (0.380 against
  0.418), because long traces dilute the 256 steps.
- **The opening matches the full-image model.** On 83 problems shared with E013's full run, the median shared opening is
  740 characters for the schedule and 99 for FastV.

## Gate decision
**G25 PASSED** (2026-12-24): `go`. It releases E025 and E026.

## Conclusion
- At one visible budget, when in the trace the image is shown matters in free generation, on these problems.
- **Not shown yet:**
  - Prompt or opening: the schedule also leaves the prompt unpruned. E025's `prompt-matched` separates the two.
  - Fresh problems: the 256 steps were read from E015's replays of this same dev set. E025 uses 300 new ones.
  - How much of FastV's loss is recovered: there is no full-image arm here. E025 has one.
  - Other models and datasets: one 4B model on MathVerse Vision Dominant. E026 adds the 8B, which is the same family.
