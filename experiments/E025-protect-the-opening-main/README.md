# E025: Protect the opening of the trace: main run on 300 fresh problems

- **Created:** 2026-12-23 · **Status:** ✓ G26 passed (`schedule_wins`), D1 `not_separated`, 2026-12-28 · **Gate:** G26
- **Design:** the agent's, delegated by the human ([decisions/0016](../../research/decisions/0016-protect-the-opening.md)).

## Pre-registration (written 2026-12-23, before any run)

**Questions.**
1. At one visible budget, is it better to spend image tokens on the opening of the trace than evenly?
2. How large are FastV's cost, its unfinished traces and DSTP's gain, on three times the problems and with the DSTP code
   corrected twice (two softmaxes, window from step l+1)?

- **Sample.** The first 300 problems of the MathVerse test split, Vision Dominant. None was used before (dev is separate).
- **Conditions.** `full`, `fastv33`, `dstp`, `sched256`, `fastv-matched` (FastV at `sched256`'s measured budget) and
  `prompt-matched` (the same budget and an unpruned prompt).
- **Cap.** 16,384 tokens. Decoding is greedy, so accuracy at any smaller cap is read from the same traces. **The decision
  is read at 8,192**, the cap of every earlier run. The larger cap answers whether capped traces would have finished.
- **Primary test (G26).** `sched256` − `fastv-matched`: 95 % CI above 0 and exact McNemar p < 0.05, budgets within 0.01.
- **Second test,** read only if the first wins: `sched256` − `prompt-matched`. A win means the first steps matter and not
  only the unpruned prompt.
- **Estimates, not tests:** full − FastV, DSTP − FastV, schedule − DSTP (budgets differ), finish rates, the share of
  FastV's lost problems that are unfinished, and accuracy by cap.
- **Resolution.** With about 20 % of the pairs differing, the standard error is about 2.6 points. A true gain of 7 to 8
  points is found about 80 % of the time. A smaller one may stay unresolved, and is then reported as unresolved.
- **On fail.** `unresolved` or `schedule_loses` is reported as it is. No other length, cap or subset replaces it.
- **If G25 failed:** `./ck run E025 --gpus 0 --only full fastv33 dstp --override-gates "G25 failed: estimates only"`.
- **Cost.** About 120 job-hours, about 40 h of wall time (four conditions in parallel, then two).

## Amendment 1 (2026-12-23, before any run)

- **Matched budget.** `fastv-matched` and `prompt-matched` take `sched256`'s visible share over the first 8,192 steps of each trace, the cap at which G26 is read. Before, the share was taken over whole traces of up to 16,384 steps. The budget check in the analysis uses the same 8,192 steps. The rule is unchanged.
- **Scorer.** MathVerse answers are scored by rule, version 2 (`src/cuekeep/eval/mathverse_scoring.py`). Version 1 marked many correct free form answers wrong, for example 113.1 against the gold "Area =113.1 cm^2". On E013's saved outputs version 2 accepts 68 more of 583 answers and rejects none it had accepted. All 68 state the gold value.
- **Pins.** The model and MathVerse revisions are fixed in the config.
- **Logging.** Each step's attention on the image, DSTP score and entropy at layers 1, 18 and 35, without changing any output.
- **Smoke.** `./ck smoke E025` runs all six conditions on 2 problems first.

## Amendment 2 (2026-12-23, before any run): scorer version 3

MathVerse answers are scored with version 3 of the rules and not version 2 ([decision 0017](../../research/decisions/0017-mathverse-scorer-v3.md)).
It fixes nine verdicts found wrong by reading E013's answers. On E013's saved outputs only those nine verdicts change.
The pass rules and thresholds are unchanged.

## Amendment 3 (2026-12-26, after the run had started): one more contrast and a reading of all three

Written on 2026-12-26, after the run had started and before any of its results were brought to the repository. It changes the
analysis only. No condition, sample, threshold or verdict of G26 changes: the pass rule, the verdict strings and
`gate/opening_beats_prompt_only` stay as they are.

A difference "a minus b" is **shown** when its 95 % CI is above 0 and exact McNemar p < 0.05, at the cap of 8,192 tokens, paired by
problem. Anything else is **not shown**.

- **New reported contrast, C:** `prompt-matched` minus `fastv-matched`.
- **New reading, D1.** With A = `sched256` minus `fastv-matched`, B = `sched256` minus `prompt-matched` and C as above, take the
  first line that applies. When the G26 analysis is incomplete or has the budget flag, D1 is `not_read`. It is also `not_read` when
  the visible share of `prompt-matched` differs from `sched256`'s by more than 0.01, the limit G26 already uses for
  `fastv-matched`. The analysis stores D1 in `gate/d1` and prints it with A, B and C, each marked shown or not shown.

| First line that applies | D1 |
|---|---|
| A is shown and B is shown | `opening` |
| else C is shown | `prompt` |
| else A is shown | `not_separated` |
| else | `no_effect_shown` |

- **Descriptive only, decides nothing:** A by thirds of the trace length of the `full` run. The problems are sorted by the
  `output_tokens` of `full`, ties by id, into three equal groups. For each third: n, the difference and its CI, and the mean
  visible share of `sched256` and of `fastv-matched`.
- C is not corrected for multiple comparisons. `no_effect_shown` means that no gain is shown. A loss is printed as one.
- The cut by thirds had been looked at before on E024 (dev problems) and on E026 (the 8B model, on 150 of these 300 problems).

## Runs

| Date | Conditions | Run | Notes |
|---|---|---|---|
| 2026-12-23 to 26 | all six, 300 problems each | `runs/E025-protect-the-opening-main/<condition>` | commit `4f4a50f` with local changes. Interrupted and resumed on several pods, `fastv33` once after a GPU memory error. Curated in `results/` |

## Results

Tables at 8,192 tokens, where the gate is read. The server's analysis is [results/analysis.md](results/analysis.md); the same
with D1 and the thirds table is [results/analysis_with_d1.md](results/analysis_with_d1.md). Audit and follow-ups:
[results/exploratory.md](results/exploratory.md).

| condition | accuracy % | traces finished % | mean visible image share |
|---|---|---|---|
| `full` | 59.7 | 78.7 | 1.000 |
| `sched256` | 56.0 | 78.3 | 0.421 |
| `prompt-matched` | 51.3 | 72.0 | 0.423 |
| `dstp` | 51.3 | 75.7 | 0.386 |
| `fastv-matched` | 49.0 | 72.0 | 0.423 |
| `fastv33` | 47.7 | 73.0 | 0.333 |

| paired difference, points | [95 % CI] | gained / lost | McNemar p | read as |
|---|---|---|---|---|
| A: `sched256` − `fastv-matched` | +7.0 [2.3, 11.7] | 38 / 17 | 0.0065 | decides G26: **shown** |
| B: `sched256` − `prompt-matched` | +4.7 [0.0, 9.7] | 36 / 22 | 0.087 | second test: **not shown** |
| C: `prompt-matched` − `fastv-matched` | +2.3 [−1.7, 6.3] | 21 / 14 | 0.31 | not shown |
| `sched256` − `fastv33` | +8.3 [3.0, 13.7] | 49 / 24 | 0.0046 | estimate |
| `full` − `sched256` | +3.7 [−0.3, 7.7] | 24 / 13 | 0.099 | not shown |
| `dstp` − `fastv33` | +3.7 [−0.7, 8.0] | 27 / 16 | 0.13 | not shown |

**D1 (Amendment 3): `not_separated`.** The schedule beats even pruning. Whether the unpruned prompt or the first 256 steps
give the gain is not settled.

At its own 16,384-token cap the accuracies are 63.7 (full), 60.3 (schedule), 56.3 (prompt-matched and DSTP), 52.7
(matched) and 51.7 (FastV 33 %). The registered reading is at 8,192.

**By thirds of the full run's trace length** (descriptive, decides nothing), `sched256` − `fastv-matched`: +13.0 [6, 20],
+11.0 [3, 19], −3.0 [−12, 6]. The schedule's visible share is 0.510, 0.397 and 0.362 against 0.42 for the control.

**Audit:** all 1,800 items rescore from their raw outputs to the stored verdict. Every row shows the image share its
condition should give. No problem is shared with the dev sets of E013 or E024. E026's 150 problems are among the 300.

**Exploratory** ([exploratory.py](exploratory.py), decided after the data):
- **The gain is mostly fewer unfinished traces.** On the 198 problems both finish, the schedule solves 143 and matched
  FastV 137 (p 0.26). This differs from E024 and E026, where most of the gain was different answers.
- **Loops.** Unfinished traces that repeat themselves: full 17, schedule 17, prompt-matched 28, matched FastV 35,
  FastV 33 % 29. Schedule against matched, paired, p 0.0064. Same direction on E024's dev problems (3 against 5). **Not on
  the 8B** (E026), where loops are rare (1 to 4 per condition).
- **More image on short traces does not explain it alone.** In the middle third the schedule saw less image than the
  control and still gained 11 points.
- **The opening matches the full run:** median shared text of 704 characters for the schedule, about 110 to 120 for the two
  controls.

## Gate decision
**G26 PASSED** (2026-12-28): `schedule_wins`.

## Conclusion
- At one visible budget, keeping the image whole for the prompt and the first 256 steps beats spreading it evenly, on 300
  problems no earlier run had used.
- **Not shown:** that the first 256 steps do it rather than the unpruned prompt. Under the approved plan this reads as "keep
  prompt and opening whole, cause open".
- The schedule's gap to the full image (3.7 points) is not resolved. The interval allows up to 8.
- **Limits:**
  - One model (the 8B result is the same family) and one benchmark with small images.
  - Masks only: no memory or time is saved or measured.
  - Amendment 3 was written before any result reached the repository. By the server's clock the run had ended about two
    hours earlier.
