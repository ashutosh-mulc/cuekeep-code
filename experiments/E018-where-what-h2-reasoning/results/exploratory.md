## E018 exploratory (not pre-registered; decides nothing)

### A. ChartQA generation length

| model | condition | median tokens | mean tokens | capped % | capped traces that loop |
|---|---|---|---|---|---|
| Thinking | full | 141 | 340 | 0 | 0/0 |
| Thinking | fastv | 378 | 2691 | 28 | 27/28 |
| Thinking | random | 844 | 2922 | 29 | 29/29 |
| Instruct | full | 3 | 4 | 0 | 0/0 |
| Instruct | fastv | 3 | 4 | 0 | 0/0 |
| Instruct | random | 3 | 4 | 0 | 0/0 |

### B. ChartQA, FastV against Full

| model | lost items | of them capped | finished items: n, Full, FastV, difference |
|---|---|---|---|
| Thinking | 47 | 24 | 72, 86.1, 58.3, -27.8 |
| Instruct | 37 | 0 | 100, 72.0, 38.0, -34.0 |

### C. CountBenchQA errors

| model | condition | wrong | too low | too high | no number |
|---|---|---|---|---|---|
| Thinking | full | 9 | 4 | 3 | 2 |
| Thinking | fastv | 50 | 45 | 3 | 2 |
| Thinking | random | 63 | 56 | 3 | 4 |
| Instruct | full | 19 | 10 | 9 | 0 |
| Instruct | fastv | 43 | 42 | 1 | 0 |
| Instruct | random | 66 | 66 | 0 | 0 |

### D. All cells: accuracy (%) and FastV minus Random (points)

| model | task | Full | FastV | Random | FastV − Random |
|---|---|---|---|---|---|
| Thinking | refcoco | 88.0 | 61.0 | 69.0 | -8.0 |
| Thinking | textvqa | 77.0 | 77.5 | 56.9 | +20.6 |
| Thinking | countbench | 91.0 | 50.0 | 37.0 | +13.0 |
| Thinking | chartqa | 86.0 | 42.0 | 27.0 | +15.0 |
| Instruct | refcoco | 87.0 | 56.0 | 71.0 | -15.0 |
| Instruct | textvqa | 84.4 | 80.4 | 68.7 | +11.7 |
| Instruct | countbench | 81.0 | 57.0 | 34.0 | +23.0 |
| Instruct | chartqa | 72.0 | 38.0 | 40.0 | -2.0 |
