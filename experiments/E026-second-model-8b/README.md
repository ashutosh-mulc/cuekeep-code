# E026: The main findings on Qwen3-VL-8B-Thinking

- **Created:** 2026-12-23 · **Status:** ✓ G27 passed (`replicates`), 2026-12-25 · **Gate:** G27
- **Design:** the agent's, delegated by the human ([decisions/0016](../../research/decisions/0016-protect-the-opening.md)).

## Pre-registration (written 2026-12-23, before any run)

**Question.** Do FastV's cost and the need for the image during the trace hold on a second, larger thinking model?

- **Sample.** The first 150 of E025's problems. Greedy, 8,192-token cap.
- **Conditions.** `full`, `fastv33`, `img-0` (the prompt reads the image, no generated token can), `sched256`,
  `fastv-matched`.
- **Rule (G27).** *Replicates* if `full` − `fastv33` and `full` − `img-0` both have a 95 % CI above 0 and McNemar p < 0.05.
  The schedule's gain is reported with its CI and does not decide, because 150 problems resolve only about 11 points.
- **On fail.** The paper says which finding did not carry over.
- **Limits.** The same model family. A second family would need a new adapter. No late cutoff, which needs a reference run.
- **If G25 failed:** `./ck run E026 --gpus 0 --only full fastv33 img-0 --override-gates "G25 failed: replication only"`.
- **Cost.** About 50 job-hours, about 20 h of wall time, scaled from the 4B runs (not measured on 8B). About 20 GB of GPU
  memory per condition, also not measured: `./ck smoke E026` prints it.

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
| 2026-12-24 to 25 | all five, 150 problems each | `runs/E026-second-model-8b/<condition>` | commit `4f4a50f` with local changes. The first attempts ran out of GPU memory while loading, before any item, on a shared card. Curated in `results/` |

## Results

Tables: [results/analysis.md](results/analysis.md). Audit and follow-ups: [results/exploratory.md](results/exploratory.md).

| condition | accuracy % [95 % CI] | traces finished % | mean visible image share |
|---|---|---|---|
| `full` | 63.3 [55.4, 70.6] | 89.3 | 1.000 |
| `sched256` | 64.0 [56.1, 71.2] | 88.7 | 0.459 |
| `fastv-matched` | 54.7 [46.7, 62.4] | 86.0 | 0.458 |
| `fastv33` | 47.3 [39.5, 55.3] | 86.0 | 0.333 |
| `img-0` | 28.7 [22.0, 36.4] | 83.3 | 0.000 |

| paired difference, points | [95 % CI] | gained / lost | McNemar p | decides G27 |
|---|---|---|---|---|
| `full` − `fastv33` | +16.0 [8.0, 24.7] | 33 / 9 | 0.0003 | yes |
| `full` − `img-0` | +34.7 [25.3, 44.0] | 61 / 9 | 1e-10 | yes |
| `sched256` − `fastv-matched` | +9.3 [2.7, 16.0] | 21 / 7 | 0.0125 | no |
| `full` − `sched256` | −0.7 [−6.0, 4.7] | 9 / 10 | 1 | no |

**Audit:** all 750 items rescore from their raw outputs to the stored verdict. Every row shows the image share its
condition should give. None of the 150 problems is in E024's dev set.

**Exploratory** ([exploratory.py](exploratory.py), decided after the data):
- **Not only more finished traces.** On problems both sides finish: `full` against `fastv33` is 84 against 67 of 119,
  `full` against `img-0` 83 against 38 of 116, `sched256` against `fastv-matched` 87 against 79 of 124. The last has
  McNemar p 0.077, so it is not resolved on that subset. The analysis rows marked `finished` are differences in how many
  traces finish.
- **The budget match does not favour the schedule.** Per generated token it saw 0.394 of the image against 0.458.
- **The opening matches the full run:** median shared text of 716 characters for the schedule, 118 for `fastv-matched`.

## Gate decision
**G27 PASSED** (2026-12-25): `replicates`.

## Conclusion
- FastV's cost and the need for the image during the trace both hold on the 8B model.
- On problems that did not pick the 256 steps, the schedule again beats FastV at the same budget. No loss against the
  full image was detected. The interval still allows about 5 points.
- **Limits:**
  - Same model family as the 4B. A second family is still missing.
  - The schedule comparisons are reported, not deciding.
  - The schedule also leaves the prompt unpruned. E025's `prompt-matched` separates the two.
  - These 150 problems are part of E025's 300, so E025 is not an independent sample for them.
  - The run configs record no model revision. The config pins `92f3c4b4` and passes it to the loader. The recorder only
    looks under the cache's `main` pointer, which a download by revision does not create.
