# E019-where-what-h3-selection: audit of the curated results (laptop; decides nothing)

Written by `python scripts/audit_wherewhat.py`. See that script's docstring for what each check does.

## 1. Rescoring from the raw outputs with the committed scorer

| condition | items | differ from stored | first differences |
|---|---|---|---|
| t-refcoco-divprune | 100 | 0 |  |
| t-refcoco-divprune-k0 | 100 | 0 |  |
| t-refcoco-downsample | 100 | 0 |  |
| t-textvqa-divprune | 100 | 0 |  |
| t-textvqa-divprune-k0 | 100 | 0 |  |
| t-textvqa-downsample | 100 | 0 |  |

600 of 600 compared items agree with the committed scorer.

## 2. Run integrity

| condition | commit | local changes | attempts | status | items (distinct) | masked layers per token | visible share |
|---|---|---|---|---|---|---|---|
| t-refcoco-divprune | 530316496 | True | 2 | ok | 100 (100) | 34 | 0.249 to 0.250 |
| t-refcoco-divprune-k0 | 530316496 | True | 2 | ok | 100 (100) | 36 | 0.249 to 0.250 |
| t-refcoco-downsample | 8255aafd9 | True | 3 | ok | 100 (100) | 0 | 0.249 to 0.261 |
| t-textvqa-divprune | 530316496 | True | 2 | ok | 100 (100) | 34 | 0.250 to 0.250 |
| t-textvqa-divprune-k0 | 530316496 | True | 2 | ok | 100 (100) | 36 | 0.250 to 0.250 |
| t-textvqa-downsample | 8255aafd9 | True | 2 | ok | 100 (100) | 0 | 0.250 to 0.256 |

- refcoco: 3 conditions, the same item ids in the same order.
- textvqa: 3 conditions, the same item ids in the same order.

