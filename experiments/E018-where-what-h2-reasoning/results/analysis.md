## G19 (H2): does the split survive reasoning, and does thinking rescue it? (W2 CountBench, R2 ChartQA)

Rules: the split survives if (ΔW2 − ΔR2) ≤ −10 points for Thinking (Δ = FastV − Full); Thinking rescues if its W2 loss is ≥ 10 points smaller than Instruct's. W2 and R2 must have passed G17's floor (≥ 20 points).

| comparison | n | a | b | a − b, pts [95% CI] | items a > b / a < b | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|
| t fastv W2 | 100 | 50.0 | 91.0 | -41.0 [-50.0, -32.0] | 0/41 | 0.000 | 0.000 |
| t fastv R2 | 100 | 37.0 | 79.0 | -42.0 [-53.0, -31.0] | 4/46 | 0.000 | 0.000 |
| t random W2 | 100 | 37.0 | 91.0 | -54.0 [-64.0, -44.0] | 1/55 | 0.000 | 0.000 |
| t random R2 | 100 | 24.0 | 79.0 | -55.0 [-65.0, -45.0] | 1/56 | 0.000 | 0.000 |
| i fastv W1 | 100 | 56.0 | 87.0 | -31.0 [-41.0, -21.0] | 2/33 | 0.000 | 0.000 |
| i fastv R1 | 100 | 80.4 | 84.4 | -4.0 [-8.9, 0.6] | 3/7 | 0.344 | 0.344 |
| i fastv W2 | 100 | 57.0 | 81.0 | -24.0 [-33.0, -14.0] | 3/27 | 0.000 | 0.000 |
| i fastv R2 | 100 | 38.0 | 71.0 | -33.0 [-43.0, -23.0] | 3/36 | 0.000 | 0.000 |
| i random W1 | 100 | 71.0 | 87.0 | -16.0 [-27.0, -6.0] | 7/23 | 0.005 | 0.010 |
| i random R1 | 100 | 68.7 | 84.4 | -15.7 [-23.8, -8.2] | 5/21 | 0.002 | 0.007 |
| i random W2 | 100 | 34.0 | 81.0 | -47.0 [-58.0, -36.0] | 3/50 | 0.000 | 0.000 |
| i random R2 | 100 | 38.0 | 71.0 | -33.0 [-42.0, -24.0] | 0/33 | 0.000 | 0.000 |

Floor (Thinking, full − blank): W2 91.0, R2 68.0 points.
ΔW2 − ΔR2 (Thinking): 1.0 [-13.0, 16.0] points.
Instruct's W2 loss − Thinking's W2 loss (same items, n = 100): -17.0 [-29.0, -5.0] points.

| condition | n | score | tokens mean / median | hit cap | thinking closed | answer parsed | visible visual share | s per item |
|---|---|---|---|---|---|---|---|---|
| t-countbench-full | 100 | 91.0 | 374 / 98 | 2.0 % | 98.0 % | 98.0 % | 1.000 | 17 |
| t-countbench-blank | 100 | 0.0 | 67 / 60 | 0.0 % | 100.0 % | 100.0 % | 1.000 | 3 |
| t-countbench-fastv | 100 | 50.0 | 453 / 119 | 2.0 % | 98.0 % | 98.0 % | 0.250 | 29 |
| t-countbench-random | 100 | 37.0 | 511 / 114 | 4.0 % | 96.0 % | 96.0 % | 0.250 | 33 |
| t-chartqa-full | 100 | 79.0 | 340 / 141 | 0.0 % | 100.0 % | 100.0 % | 1.000 | 14 |
| t-chartqa-blank | 100 | 11.0 | 694 / 479 | 2.0 % | 98.0 % | 98.0 % | 1.000 | 21 |
| t-chartqa-fastv | 100 | 37.0 | 2691 / 378 | 28.0 % | 72.0 % | 72.0 % | 0.250 | 112 |
| t-chartqa-random | 100 | 24.0 | 2922 / 844 | 29.0 % | 71.0 % | 71.0 % | 0.250 | 117 |
| i-refcoco-full | 100 | 87.0 | 43 / 42 | 0.0 % | 0.0 % | 100.0 % | 1.000 | 2 |
| i-refcoco-fastv | 100 | 56.0 | 43 / 42 | 0.0 % | 0.0 % | 100.0 % | 0.250 | 3 |
| i-refcoco-random | 100 | 71.0 | 42 / 42 | 0.0 % | 0.0 % | 100.0 % | 0.250 | 3 |
| i-textvqa-full | 100 | 84.4 | 4 / 3 | 0.0 % | 0.0 % | 100.0 % | 1.000 | 0 |
| i-textvqa-fastv | 100 | 80.4 | 4 / 3 | 0.0 % | 0.0 % | 100.0 % | 0.250 | 1 |
| i-textvqa-random | 100 | 68.7 | 3 / 3 | 0.0 % | 0.0 % | 100.0 % | 0.250 | 1 |
| i-countbench-full | 100 | 81.0 | 2 / 2 | 0.0 % | 0.0 % | 100.0 % | 1.000 | 0 |
| i-countbench-fastv | 100 | 57.0 | 2 / 2 | 0.0 % | 0.0 % | 100.0 % | 0.250 | 1 |
| i-countbench-random | 100 | 34.0 | 2 / 2 | 0.0 % | 0.0 % | 100.0 % | 0.250 | 1 |
| i-chartqa-full | 100 | 71.0 | 4 / 3 | 0.0 % | 0.0 % | 100.0 % | 1.000 | 0 |
| i-chartqa-fastv | 100 | 38.0 | 4 / 3 | 0.0 % | 0.0 % | 100.0 % | 0.250 | 1 |
| i-chartqa-random | 100 | 38.0 | 4 / 3 | 0.0 % | 0.0 % | 100.0 % | 0.250 | 1 |

**G19 verdict: does_not_survive** (does not pass). H2 fails: on W2/R2 the split does not survive reasoning. Thinking does not rescue W2.

Runs used:
- i-chartqa-fastv: runs/E018-where-what-h2-reasoning/i-chartqa-fastv
- i-chartqa-random: runs/E018-where-what-h2-reasoning/i-chartqa-random
- i-countbench-fastv: runs/E018-where-what-h2-reasoning/i-countbench-fastv
- i-countbench-random: runs/E018-where-what-h2-reasoning/i-countbench-random
- i-refcoco-fastv: runs/E018-where-what-h2-reasoning/i-refcoco-fastv
- i-refcoco-random: runs/E018-where-what-h2-reasoning/i-refcoco-random
- i-textvqa-fastv: runs/E018-where-what-h2-reasoning/i-textvqa-fastv
- i-textvqa-random: runs/E018-where-what-h2-reasoning/i-textvqa-random
- t-chartqa-fastv: runs/E018-where-what-h2-reasoning/t-chartqa-fastv
- t-chartqa-random: runs/E018-where-what-h2-reasoning/t-chartqa-random
- t-countbench-fastv: runs/E018-where-what-h2-reasoning/t-countbench-fastv
- t-countbench-random: runs/E018-where-what-h2-reasoning/t-countbench-random
