# E018-where-what-h2-reasoning: audit of the curated results (laptop; decides nothing)

Written by `python scripts/audit_wherewhat.py`. See that script's docstring for what each check does.

## 1. Rescoring from the raw outputs with the committed scorer

| condition | items | differ from stored | first differences |
|---|---|---|---|
| i-chartqa-fastv | 100 | 0 |  |
| i-chartqa-random | 100 | 0 |  |
| i-countbench-fastv | 100 | 0 |  |
| i-countbench-random | 100 | 0 |  |
| i-refcoco-fastv | 100 | 0 |  |
| i-refcoco-random | 100 | 0 |  |
| i-textvqa-fastv | 100 | 0 |  |
| i-textvqa-random | 100 | 0 |  |
| t-chartqa-fastv | 100 | 0 |  |
| t-chartqa-random | 100 | 0 |  |
| t-countbench-fastv | 100 | 0 |  |
| t-countbench-random | 100 | 0 |  |

600 of 600 compared items agree with the committed scorer. 600 rows were scored by an older scorer version whose rules have changed since, so they are not compared: the gate analyses score them again (eval/wherewhat_scoring.py, version history).

## 2. Run integrity

| condition | commit | local changes | attempts | status | items (distinct) | masked layers per token | visible share |
|---|---|---|---|---|---|---|---|
| i-chartqa-fastv | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.244 to 0.256 |
| i-chartqa-random | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.244 to 0.256 |
| i-countbench-fastv | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.244 to 0.257 |
| i-countbench-random | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.244 to 0.257 |
| i-refcoco-fastv | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.249 to 0.250 |
| i-refcoco-random | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.249 to 0.250 |
| i-textvqa-fastv | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.250 to 0.250 |
| i-textvqa-random | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.250 to 0.250 |
| t-chartqa-fastv | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.244 to 0.256 |
| t-chartqa-random | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.244 to 0.256 |
| t-countbench-fastv | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.244 to 0.257 |
| t-countbench-random | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.244 to 0.257 |

- chartqa: 4 conditions, the same item ids in the same order.
- countbench: 4 conditions, the same item ids in the same order.
- refcoco: 2 conditions, the same item ids in the same order.
- textvqa: 2 conditions, the same item ids in the same order.

## 3. ChartQA: official relaxed accuracy and a format-lenient reading (sensitivity only)

| condition | official | lenient | items rescued, by rule | year golds (scored correct) |
|---|---|---|---|---|
| i-chartqa-fastv | 38.0 | 39.0 | parenthetical gold 1 | 7 (7) |
| i-chartqa-random | 38.0 | 41.0 | list gold 1, percent sign 1, trailing period 1 | 7 (7) |
| t-chartqa-fastv | 37.0 | 44.0 | percent sign 5, list gold 1, parenthetical gold 1 | 7 (4) |
| t-chartqa-random | 24.0 | 28.0 | percent sign 3, parenthetical gold 1 | 7 (3) |

Gates use the official column. The lenient column shows how much of a ChartQA difference could be
formatting.

