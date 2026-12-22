# E017-where-what-h1-split: audit of the curated results (laptop; decides nothing)

Written by `python scripts/audit_wherewhat.py`. See that script's docstring for what each check does.

## 1. Rescoring from the raw outputs with the committed scorer

| condition | items | differ from stored | first differences |
|---|---|---|---|
| t-refcoco-fastv | 100 | 0 |  |
| t-refcoco-random | 100 | 0 |  |
| t-textvqa-fastv | 100 | 0 |  |
| t-textvqa-random | 100 | 0 |  |

200 of 200 compared items agree with the committed scorer. 200 rows were scored by an older scorer version whose rules have changed since, so they are not compared: the gate analyses score them again (eval/wherewhat_scoring.py, version history).

## 2. Run integrity

| condition | commit | local changes | attempts | status | items (distinct) | masked layers per token | visible share |
|---|---|---|---|---|---|---|---|
| t-refcoco-fastv | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.249 to 0.250 |
| t-refcoco-random | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.249 to 0.250 |
| t-textvqa-fastv | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.250 to 0.250 |
| t-textvqa-random | 2a042e051 | True | 1 | ok | 100 (100) | 34 | 0.250 to 0.250 |

- refcoco: 2 conditions, the same item ids in the same order.
- textvqa: 2 conditions, the same item ids in the same order.

