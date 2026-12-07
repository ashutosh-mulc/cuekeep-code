# G11 exploratory follow-ups (not pre-registered)

Source: experiments/E010-no-image-control/results

## Arm vd

### Where the wrong items go

| condition | correct | wrong answer | no answer (hit cap) |
|---|---|---|---|
| full | 50 | 33 | 17 |
| fastv33 | 35 | 39 | 26 |
| dstp | 40 | 41 | 19 |
| blank | 20 | 66 | 14 |

Items full gets right and FastV gets wrong: 18; FastV hit the cap on 12 of them.
Median output tokens where neither full nor FastV hit the cap (n = 67): full 2147, FastV 2140.

### Items where no condition hit the cap (n = 56; selected on an outcome)

| full | fastv33 | dstp | blank |
|---|---|---|---|
| 53.6 | 48.2 | 48.2 | 25.0 |

### Accuracy by question type (%)

| type | n | full | fastv33 | dstp | blank |
|---|---|---|---|---|---|
| free-form | 43 | 20.9 | 16.3 | 14.0 | 2.3 |
| multi-choice | 57 | 71.9 | 49.1 | 59.6 | 33.3 |

### DSTP's trigger

- Items with no trigger: 6 of 100. Triggers per item: median 52, mean 76.1, max 300. Per 1,000 output tokens: median 15.0.
- Detection score (cosine; fires below 0.75): per-item minimum, median 0.650; per-item mean, median 0.864.
- Mean visible visual fraction 0.366 (FastV: 0.333). Tokens re-admitted per trigger, median over items with a trigger: 12.2.
- Against FastV: DSTP right where FastV is wrong on 9 items; FastV right where DSTP is wrong on 4.

| does the trigger rate separate... | positives | AUROC | permutation p |
|---|---|---|---|
| items where FastV changes correctness vs full | 21 | 0.65 | 0.039 |
| items full gets right and FastV loses | 18 | 0.65 | 0.050 |
| items DSTP itself gets wrong | 60 | 0.44 | 0.334 |

## Arm vo

### Where the wrong items go

| condition | correct | wrong answer | no answer (hit cap) |
|---|---|---|---|
| full | 54 | 31 | 15 |
| fastv33 | 42 | 36 | 22 |
| dstp | 49 | 32 | 19 |
| blank | 12 | 86 | 2 |

Items full gets right and FastV gets wrong: 18; FastV hit the cap on 11 of them.
Median output tokens where neither full nor FastV hit the cap (n = 69): full 2234, FastV 2117.

### Items where no condition hit the cap (n = 62; selected on an outcome)

| full | fastv33 | dstp | blank |
|---|---|---|---|
| 62.9 | 53.2 | 59.7 | 14.5 |

### Accuracy by question type (%)

| type | n | full | fastv33 | dstp | blank |
|---|---|---|---|---|---|
| free-form | 43 | 25.6 | 25.6 | 23.3 | 0.0 |
| multi-choice | 57 | 75.4 | 54.4 | 68.4 | 21.1 |

### DSTP's trigger

- Items with no trigger: 0 of 100. Triggers per item: median 92, mean 133.2, max 374. Per 1,000 output tokens: median 34.6.
- Detection score (cosine; fires below 0.75): per-item minimum, median 0.641; per-item mean, median 0.815.
- Mean visible visual fraction 0.392 (FastV: 0.333). Tokens re-admitted per trigger, median over items with a trigger: 68.0.
- Against FastV: DSTP right where FastV is wrong on 12 items; FastV right where DSTP is wrong on 5.

| does the trigger rate separate... | positives | AUROC | permutation p |
|---|---|---|---|
| items where FastV changes correctness vs full | 24 | 0.72 | 0.002 |
| items full gets right and FastV loses | 18 | 0.77 | 0.001 |
| items DSTP itself gets wrong | 51 | 0.46 | 0.495 |

