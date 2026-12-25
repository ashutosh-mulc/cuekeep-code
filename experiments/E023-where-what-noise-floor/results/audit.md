# E023-where-what-noise-floor: audit of the curated results (laptop; decides nothing)

Written by `python scripts/audit_wherewhat.py`. See that script's docstring for what each check does.

## 1. Rescoring from the raw outputs with the committed scorer

| condition | items | differ from stored | first differences |
|---|---|---|---|
| i-chartqa-full-rerun | 100 | 0 |  |
| i-countbench-full-rerun | 100 | 0 |  |
| i-refcoco-full-rerun | 100 | 0 |  |
| i-textvqa-full-rerun | 100 | 0 |  |
| t-chartqa-full-rerun | 100 | 0 |  |
| t-countbench-full-rerun | 100 | 0 |  |
| t-refcoco-fastv-rerun | 100 | 0 |  |
| t-refcoco-full-rerun | 100 | 0 |  |
| t-textvqa-fastv-rerun | 100 | 0 |  |
| t-textvqa-full-rerun | 100 | 0 |  |

1000 of 1000 compared items agree with the committed scorer.

## 2. Run integrity

| condition | commit | local changes | attempts | status | items (distinct) | masked layers per token | visible share |
|---|---|---|---|---|---|---|---|
| i-chartqa-full-rerun | 530316496 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| i-countbench-full-rerun | 530316496 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| i-refcoco-full-rerun | 530316496 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| i-textvqa-full-rerun | 530316496 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-chartqa-full-rerun | 530316496 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-countbench-full-rerun | 530316496 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-refcoco-fastv-rerun | 530316496 | True | 2 | ok | 100 (100) | 34 | 0.249 to 0.250 |
| t-refcoco-full-rerun | 530316496 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-textvqa-fastv-rerun | 530316496 | True | 1 | ok | 100 (100) | 34 | 0.250 to 0.250 |
| t-textvqa-full-rerun | 530316496 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |

- chartqa: 2 conditions, the same item ids in the same order.
- countbench: 2 conditions, the same item ids in the same order.
- refcoco: 3 conditions, the same item ids in the same order.
- textvqa: 3 conditions, the same item ids in the same order.

## 3. ChartQA: official relaxed accuracy and a format-lenient reading (sensitivity only)

| condition | official | lenient | items rescued, by rule | year golds (scored correct) |
|---|---|---|---|---|
| i-chartqa-full-rerun | 72.0 | 73.0 | parenthetical gold 1 | 7 (7) |
| t-chartqa-full-rerun | 83.0 | 88.0 | list gold 2, parenthetical gold 2, unevaluated expr. 1 | 7 (7) |

Gates use the official column. The lenient column shows how much of a ChartQA difference could be
formatting.

