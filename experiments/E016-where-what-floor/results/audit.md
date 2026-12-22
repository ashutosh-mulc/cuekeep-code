# E016-where-what-floor: audit of the curated results (laptop; decides nothing)

Written by `python scripts/audit_wherewhat.py`. See that script's docstring for what each check does.

## 1. Rescoring from the raw outputs with the committed scorer

| condition | items | differ from stored | first differences |
|---|---|---|---|
| i-chartqa-blank | 100 | 0 |  |
| i-chartqa-full | 100 | 0 |  |
| i-countbench-blank | 100 | 0 |  |
| i-countbench-full | 100 | 0 |  |
| i-refcoco-blank | 100 | 0 |  |
| i-refcoco-full | 100 | 0 |  |
| i-textvqa-blank | 100 | 0 |  |
| i-textvqa-full | 100 | 0 |  |
| t-chartqa-blank | 100 | 0 |  |
| t-chartqa-full | 100 | 0 |  |
| t-countbench-blank | 100 | 0 |  |
| t-countbench-full | 100 | 0 |  |
| t-refcoco-blank | 100 | 0 |  |
| t-refcoco-full | 100 | 0 |  |
| t-textvqa-blank | 100 | 0 |  |
| t-textvqa-full | 100 | 0 |  |

800 of 800 compared items agree with the committed scorer. 800 rows were scored by an older scorer version whose rules have changed since, so they are not compared: the gate analyses score them again (eval/wherewhat_scoring.py, version history).

## 2. Run integrity

| condition | commit | local changes | attempts | status | items (distinct) | masked layers per token | visible share |
|---|---|---|---|---|---|---|---|
| i-chartqa-blank | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| i-chartqa-full | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| i-countbench-blank | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| i-countbench-full | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| i-refcoco-blank | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| i-refcoco-full | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| i-textvqa-blank | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| i-textvqa-full | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-chartqa-blank | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-chartqa-full | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-countbench-blank | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-countbench-full | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-refcoco-blank | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-refcoco-full | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-textvqa-blank | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |
| t-textvqa-full | 2a042e051 | True | 1 | ok | 100 (100) | 0 | 1.000 to 1.000 |

- chartqa: 4 conditions, the same item ids in the same order.
- countbench: 4 conditions, the same item ids in the same order.
- refcoco: 4 conditions, the same item ids in the same order.
- textvqa: 4 conditions, the same item ids in the same order.

## 3. ChartQA: official relaxed accuracy and a format-lenient reading (sensitivity only)

| condition | official | lenient | items rescued, by rule | year golds (scored correct) |
|---|---|---|---|---|
| i-chartqa-blank | 10.0 | 10.0 | none | 7 (7) |
| i-chartqa-full | 71.0 | 73.0 | trailing period 1, parenthetical gold 1 | 7 (7) |
| t-chartqa-blank | 11.0 | 11.0 | none | 7 (7) |
| t-chartqa-full | 79.0 | 92.0 | percent sign 6, parenthetical gold 3, list gold 2, trailing period 1, unevaluated expr. 1 | 7 (7) |

Gates use the official column. The lenient column shows how much of a ChartQA difference could be
formatting.

