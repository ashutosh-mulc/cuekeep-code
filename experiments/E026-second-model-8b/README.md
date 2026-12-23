# E026: The main findings on Qwen3-VL-8B-Thinking

- **Created:** 2026-12-23 · **Status:** ☐ pre-registered, held by G25 · **Gate:** G27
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

## Results

## Gate decision
Not decided.
