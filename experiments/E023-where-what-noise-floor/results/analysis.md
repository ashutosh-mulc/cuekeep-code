## G24: is each where-vs-what threshold above the run-to-run noise?

Rule: each threshold (points) must exceed the noise band of the statistic it reads, 1.96 × the standard deviation that run-to-run noise alone gives that statistic on these items. A run of a condition adds half of its rerun pair's variance to a paired difference; a condition without a rerun borrows its cell's Full. Thresholds inside the band go to the human before their gate is decided.

| run | n | rerun − run (pts) | sd of a paired difference (pts) | 95 % band (pts) | score changed | answer changed |
|---|---|---|---|---|---|---|
| i-chartqa-full | 100 | 0.0 | 0.0 | ±0.0 | 0.0 % | 0.0 % |
| i-countbench-full | 100 | 0.0 | 0.0 | ±0.0 | 0.0 % | 0.0 % |
| i-refcoco-full | 100 | 0.0 | 0.0 | ±0.0 | 0.0 % | 25.0 % |
| i-textvqa-full | 100 | -0.7 | 0.7 | ±1.4 | 1.0 % | 1.0 % |
| t-chartqa-full | 100 | -3.0 | 1.7 | ±3.4 | 3.0 % | 6.0 % |
| t-countbench-full | 100 | -4.0 | 2.0 | ±3.9 | 4.0 % | 5.0 % |
| t-refcoco-fastv | 100 | 1.0 | 1.0 | ±2.0 | 1.0 % | 8.0 % |
| t-refcoco-full | 100 | 0.0 | 1.4 | ±2.8 | 2.0 % | 14.0 % |
| t-textvqa-fastv | 100 | 0.9 | 0.9 | ±1.8 | 1.0 % | 1.0 % |
| t-textvqa-full | 100 | 0.0 | 0.0 | ±0.0 | 0.0 % | 0.0 % |

| threshold | points | noise band (pts) | above the noise | noise from |
|---|---|---|---|---|
| G17 floor refcoco (Thinking) | 20 | 2.8 | yes | t-refcoco-full, t-refcoco-full (Full's noise stands in) |
| G17 floor textvqa (Thinking) | 20 | 0.0 | yes | t-textvqa-full, t-textvqa-full (Full's noise stands in) |
| G17 floor countbench (Thinking) | 20 | 3.9 | yes | t-countbench-full, t-countbench-full (Full's noise stands in) |
| G17 floor chartqa (Thinking) | 20 | 3.4 | yes | t-chartqa-full, t-chartqa-full (Full's noise stands in) |
| G18 W1 loss | 15 | 2.4 | yes | t-refcoco-fastv, t-refcoco-full |
| G18 R1 tolerance | 3 | 1.2 | yes | t-textvqa-fastv, t-textvqa-full |
| G18 negative rule | 10 | 2.4 | yes | t-refcoco-fastv, t-refcoco-full |
| G19 split survives | 10 | 5.1 | yes | t-chartqa-full, t-chartqa-full (Full's noise stands in), t-countbench-full, t-countbench-full (Full's noise stands in) |
| G19 rescue | 10 | 3.9 | yes | i-countbench-full, i-countbench-full (Full's noise stands in), t-countbench-full, t-countbench-full (Full's noise stands in) |
| G20 R tolerance textvqa | 3 | 1.2 | yes | t-textvqa-fastv, t-textvqa-full (Full's noise stands in) |

**G24 verdict: above_noise** (passes). Every threshold sits above the noise.

| condition | n | score | tokens mean / median | hit cap | thinking closed | answer parsed | visible visual share | s per item |
|---|---|---|---|---|---|---|---|---|
| i-chartqa-full | 100 | 72.0 | 4 / 3 | 0.0 % | n/a | 100.0 % | 1.000 | 0 |
| i-countbench-full | 100 | 81.0 | 2 / 2 | 0.0 % | n/a | 100.0 % | 1.000 | 0 |
| i-refcoco-full | 100 | 87.0 | 43 / 42 | 0.0 % | n/a | 100.0 % | 1.000 | 2 |
| i-textvqa-full | 100 | 84.4 | 4 / 3 | 0.0 % | n/a | 100.0 % | 1.000 | 0 |
| t-chartqa-full | 100 | 86.0 | 340 / 141 | 0.0 % | 100.0 % | 100.0 % | 1.000 | 14 |
| t-countbench-full | 100 | 91.0 | 374 / 98 | 2.0 % | 98.0 % | 98.0 % | 1.000 | 17 |
| t-refcoco-fastv | 100 | 61.0 | 560 / 206 | 2.0 % | 98.0 % | 97.0 % | 0.250 | 30 |
| t-refcoco-full | 100 | 88.0 | 232 / 164 | 0.0 % | 100.0 % | 100.0 % | 1.000 | 9 |
| t-textvqa-fastv | 100 | 77.5 | 361 / 85 | 3.0 % | 97.0 % | 97.0 % | 0.250 | 24 |
| t-textvqa-full | 100 | 77.0 | 199 / 78 | 1.0 % | 99.0 % | 99.0 % | 1.000 | 12 |
| i-chartqa-full-rerun | 100 | 72.0 | 4 / 3 | 0.0 % | n/a | 100.0 % | 1.000 | 1 |
| i-countbench-full-rerun | 100 | 81.0 | 2 / 2 | 0.0 % | n/a | 100.0 % | 1.000 | 1 |
| i-refcoco-full-rerun | 100 | 87.0 | 43 / 42 | 0.0 % | n/a | 100.0 % | 1.000 | 2 |
| i-textvqa-full-rerun | 100 | 83.7 | 4 / 3 | 0.0 % | n/a | 100.0 % | 1.000 | 1 |
| t-chartqa-full-rerun | 100 | 83.0 | 341 / 140 | 1.0 % | 99.0 % | 99.0 % | 1.000 | 18 |
| t-countbench-full-rerun | 100 | 87.0 | 523 / 98 | 4.0 % | 96.0 % | 96.0 % | 1.000 | 24 |
| t-refcoco-fastv-rerun | 100 | 62.0 | 561 / 206 | 3.0 % | 97.0 % | 95.0 % | 0.250 | 45 |
| t-refcoco-full-rerun | 100 | 88.0 | 316 / 166 | 1.0 % | 99.0 % | 99.0 % | 1.000 | 16 |
| t-textvqa-fastv-rerun | 100 | 78.4 | 281 / 85 | 2.0 % | 98.0 % | 98.0 % | 0.250 | 22 |
| t-textvqa-full-rerun | 100 | 77.0 | 203 / 78 | 1.0 % | 99.0 % | 99.0 % | 1.000 | 12 |

**Scorer version 1 (as stored): verdict above_noise; version 2: above_noise.** Same decision either way.

## Scorer

Rows scored by an older scorer version were scored again with version 2 from their outputs (eval/wherewhat_scoring.py, version history), so every condition here is read with one scorer.

| run | rows | scored again | score changed | no outputs (kept as stored) |
|---|---|---|---|---|
| `E016-where-what-floor/i-chartqa-full` | 100 | 100 | 1 | 0 |
| `E016-where-what-floor/i-textvqa-full` | 100 | 100 | 0 | 0 |
| `E016-where-what-floor/t-chartqa-full` | 100 | 100 | 7 | 0 |
| `E016-where-what-floor/t-textvqa-full` | 100 | 100 | 0 | 0 |
| `E017-where-what-h1-split/t-textvqa-fastv` | 100 | 100 | 0 | 0 |

Runs used:
- i-chartqa-full-rerun: runs/E023-where-what-noise-floor/i-chartqa-full-rerun
- i-countbench-full-rerun: runs/E023-where-what-noise-floor/i-countbench-full-rerun
- i-refcoco-full-rerun: runs/E023-where-what-noise-floor/i-refcoco-full-rerun
- i-textvqa-full-rerun: runs/E023-where-what-noise-floor/i-textvqa-full-rerun
- t-chartqa-full-rerun: runs/E023-where-what-noise-floor/t-chartqa-full-rerun
- t-countbench-full-rerun: runs/E023-where-what-noise-floor/t-countbench-full-rerun
- t-refcoco-fastv-rerun: runs/E023-where-what-noise-floor/t-refcoco-fastv-rerun
- t-refcoco-full-rerun: runs/E023-where-what-noise-floor/t-refcoco-full-rerun
- t-textvqa-fastv-rerun: runs/E023-where-what-noise-floor/t-textvqa-fastv-rerun
- t-textvqa-full-rerun: runs/E023-where-what-noise-floor/t-textvqa-full-rerun
