<!-- `./ck analyze E018 --no-write` on the laptop, 2026-12-22, scorer version 2 (decision 0014).
     analysis.md beside it is the server's original, scorer version 1. -->

## G19 (H2): does the split survive reasoning, and does thinking rescue it? (W2 CountBench, R2 ChartQA)

Rules: the split survives if (ΔW2 − ΔR2) ≤ −10 points for Thinking (Δ = FastV − Full); Thinking rescues if its W2 loss is ≥ 10 points smaller than Instruct's. W2 and R2 must have passed G17's floor (≥ 20 points).

| comparison | n | a | b | a − b, pts [95% CI] | items a > b / a < b | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|
| t fastv W2 | 100 | 50.0 | 91.0 | -41.0 [-50.0, -32.0] | 0/41 | 0.000 | 0.000 |
| t fastv R2 | 100 | 42.0 | 86.0 | -44.0 [-55.0, -33.0] | 3/47 | 0.000 | 0.000 |
| t random W2 | 100 | 37.0 | 91.0 | -54.0 [-64.0, -44.0] | 1/55 | 0.000 | 0.000 |
| t random R2 | 100 | 27.0 | 86.0 | -59.0 [-68.0, -49.0] | 0/59 | 0.000 | 0.000 |
| i fastv W1 | 100 | 56.0 | 87.0 | -31.0 [-41.0, -21.0] | 2/33 | 0.000 | 0.000 |
| i fastv R1 | 100 | 80.4 | 84.4 | -4.0 [-8.9, 0.6] | 3/7 | 0.344 | 0.344 |
| i fastv W2 | 100 | 57.0 | 81.0 | -24.0 [-33.0, -14.0] | 3/27 | 0.000 | 0.000 |
| i fastv R2 | 100 | 38.0 | 72.0 | -34.0 [-44.0, -24.0] | 3/37 | 0.000 | 0.000 |
| i random W1 | 100 | 71.0 | 87.0 | -16.0 [-27.0, -6.0] | 7/23 | 0.005 | 0.010 |
| i random R1 | 100 | 68.7 | 84.4 | -15.7 [-23.8, -8.2] | 5/21 | 0.002 | 0.007 |
| i random W2 | 100 | 34.0 | 81.0 | -47.0 [-58.0, -36.0] | 3/50 | 0.000 | 0.000 |
| i random R2 | 100 | 40.0 | 72.0 | -32.0 [-41.0, -23.0] | 0/32 | 0.000 | 0.000 |

Floor (Thinking, full − blank): W2 91.0, R2 75.0 points.
ΔW2 − ΔR2 (Thinking): 3.0 [-11.0, 17.0] points.
Instruct's W2 loss − Thinking's W2 loss (same items, n = 100): -17.0 [-29.0, -5.0] points.

| condition | n | score | tokens mean / median | hit cap | thinking closed | answer parsed | visible visual share | s per item |
|---|---|---|---|---|---|---|---|---|
| t-countbench-full | 100 | 91.0 | 374 / 98 | 2.0 % | 98.0 % | 98.0 % | 1.000 | 17 |
| t-countbench-blank | 100 | 0.0 | 67 / 60 | 0.0 % | 100.0 % | 100.0 % | 1.000 | 3 |
| t-countbench-fastv | 100 | 50.0 | 453 / 119 | 2.0 % | 98.0 % | 98.0 % | 0.250 | 29 |
| t-countbench-random | 100 | 37.0 | 511 / 114 | 4.0 % | 96.0 % | 96.0 % | 0.250 | 33 |
| t-chartqa-full | 100 | 86.0 | 340 / 141 | 0.0 % | 100.0 % | 100.0 % | 1.000 | 14 |
| t-chartqa-blank | 100 | 11.0 | 694 / 479 | 2.0 % | 98.0 % | 98.0 % | 1.000 | 21 |
| t-chartqa-fastv | 100 | 42.0 | 2691 / 378 | 28.0 % | 72.0 % | 72.0 % | 0.250 | 112 |
| t-chartqa-random | 100 | 27.0 | 2922 / 844 | 29.0 % | 71.0 % | 71.0 % | 0.250 | 117 |
| i-refcoco-full | 100 | 87.0 | 43 / 42 | 0.0 % | n/a | 100.0 % | 1.000 | 2 |
| i-refcoco-fastv | 100 | 56.0 | 43 / 42 | 0.0 % | n/a | 100.0 % | 0.250 | 3 |
| i-refcoco-random | 100 | 71.0 | 42 / 42 | 0.0 % | n/a | 100.0 % | 0.250 | 3 |
| i-textvqa-full | 100 | 84.4 | 4 / 3 | 0.0 % | n/a | 100.0 % | 1.000 | 0 |
| i-textvqa-fastv | 100 | 80.4 | 4 / 3 | 0.0 % | n/a | 100.0 % | 0.250 | 1 |
| i-textvqa-random | 100 | 68.7 | 3 / 3 | 0.0 % | n/a | 100.0 % | 0.250 | 1 |
| i-countbench-full | 100 | 81.0 | 2 / 2 | 0.0 % | n/a | 100.0 % | 1.000 | 0 |
| i-countbench-fastv | 100 | 57.0 | 2 / 2 | 0.0 % | n/a | 100.0 % | 0.250 | 1 |
| i-countbench-random | 100 | 34.0 | 2 / 2 | 0.0 % | n/a | 100.0 % | 0.250 | 1 |
| i-chartqa-full | 100 | 72.0 | 4 / 3 | 0.0 % | n/a | 100.0 % | 1.000 | 0 |
| i-chartqa-fastv | 100 | 38.0 | 4 / 3 | 0.0 % | n/a | 100.0 % | 0.250 | 1 |
| i-chartqa-random | 100 | 40.0 | 4 / 3 | 0.0 % | n/a | 100.0 % | 0.250 | 1 |

**G19 verdict: does_not_survive** (does not pass). H2 fails: on W2/R2 the split does not survive reasoning. Thinking does not rescue W2.

**Scorer version 1 (as stored): verdict does_not_survive; version 2: does_not_survive.** Same decision either way.

## Filtered readout: the items where the image changes the answer

Added 2026-12-22 at the human's request; reported, not the gate's decision. An item is kept for a model and dataset when it is right with the full image and wrong with the gray one in that model's Full and No-image runs (`runs/E016-where-what-floor`), where right means a score ≥ 0.5. The runs cover every item, so the rule can change without a rerun.

| model | cell | dataset | items | right with Full | right with No image | kept | Full read from |
|---|---|---|---|---|---|---|---|
| t | W1 | refcoco | 100 | 88 | 0 | 88 | the run the items were chosen on (biased toward a loss) |
| t | R1 | textvqa | 100 | 80 | 3 | 77 | the run the items were chosen on (biased toward a loss) |
| t | W2 | countbench | 100 | 91 | 0 | 91 | the run the items were chosen on (biased toward a loss) |
| t | R2 | chartqa | 100 | 86 | 11 | 75 | the run the items were chosen on (biased toward a loss) |
| i | W1 | refcoco | 100 | 87 | 7 | 81 | the run the items were chosen on (biased toward a loss) |
| i | R1 | textvqa | 100 | 86 | 6 | 80 | the run the items were chosen on (biased toward a loss) |
| i | W2 | countbench | 100 | 81 | 1 | 80 | the run the items were chosen on (biased toward a loss) |
| i | R2 | chartqa | 100 | 72 | 10 | 62 | the run the items were chosen on (biased toward a loss) |

Kept for both models (the items a Thinking − Instruct comparison uses): refcoco 75, textvqa 70, countbench 78, chartqa 56.

No threshold is applied here (F7, review of 2026-12-22): the gate's rules were set for all items, and a filtered population has other base rates. `image_needed` keeps only items Full got right, so a difference from Full read on that same run is biased toward a loss: a rerun of Full would lose some of them by chance alone. Where E023's rerun of Full exists, Full is read from the rerun (the items are chosen on one run and measured on another), which removes that bias. Differences between two pruned conditions (FastV − Random, a method − FastV) carry no such bias either way.

### G19 (H2): does the split survive reasoning, and does thinking rescue it? (W2 CountBench, R2 ChartQA), on the kept items

Rules: the split survives if (ΔW2 − ΔR2) ≤ −10 points for Thinking (Δ = FastV − Full); Thinking rescues if its W2 loss is ≥ 10 points smaller than Instruct's. W2 and R2 must have passed G17's floor (≥ 20 points).

| comparison | n | a | b | a − b, pts [95% CI] | items a > b / a < b | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|
| t fastv W2 | 91 | 54.9 | 100.0 | -45.1 [-54.9, -35.2] | 0/41 | 0.000 | 0.000 |
| t fastv R2 | 75 | 42.7 | 100.0 | -57.3 [-68.0, -45.3] | 0/43 | 0.000 | 0.000 |
| t random W2 | 91 | 39.6 | 100.0 | -60.4 [-70.3, -50.5] | 0/55 | 0.000 | 0.000 |
| t random R2 | 75 | 28.0 | 100.0 | -72.0 [-81.3, -61.3] | 0/54 | 0.000 | 0.000 |
| i fastv W1 | 81 | 59.3 | 100.0 | -40.7 [-51.9, -29.6] | 0/33 | 0.000 | 0.000 |
| i fastv R1 | 80 | 91.9 | 96.9 | -5.0 [-10.4, -0.6] | 2/6 | 0.289 | 0.289 |
| i fastv W2 | 80 | 66.2 | 100.0 | -33.8 [-43.8, -23.8] | 0/27 | 0.000 | 0.000 |
| i fastv R2 | 62 | 41.9 | 100.0 | -58.1 [-69.4, -45.2] | 0/36 | 0.000 | 0.000 |
| i random W1 | 81 | 74.1 | 100.0 | -25.9 [-35.8, -17.3] | 0/21 | 0.000 | 0.000 |
| i random R1 | 80 | 76.2 | 96.9 | -20.6 [-29.8, -12.4] | 1/19 | 0.000 | 0.000 |
| i random W2 | 80 | 37.5 | 100.0 | -62.5 [-72.5, -51.2] | 0/50 | 0.000 | 0.000 |
| i random R2 | 62 | 48.4 | 100.0 | -51.6 [-64.5, -38.7] | 0/32 | 0.000 | 0.000 |

Floor (Thinking, full − blank): W2 100.0, R2 100.0 points.
ΔW2 − ΔR2 (Thinking): 12.3 [-2.9, 27.0] points.
Instruct's W2 loss − Thinking's W2 loss (same items, n = 78): -12.8 [-26.9, 0.0] points.


Some Full runs above are the runs the items were chosen on, so the differences from Full above lean toward a loss. The same quantities on the items the gray image gets wrong, a rule that does not read Full:

### G19 (H2): does the split survive reasoning, and does thinking rescue it? (W2 CountBench, R2 ChartQA), on the items the gray image gets wrong (Full not read by the rule)

Rules: the split survives if (ΔW2 − ΔR2) ≤ −10 points for Thinking (Δ = FastV − Full); Thinking rescues if its W2 loss is ≥ 10 points smaller than Instruct's. W2 and R2 must have passed G17's floor (≥ 20 points).

| comparison | n | a | b | a − b, pts [95% CI] | items a > b / a < b | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|
| t fastv W2 | 100 | 50.0 | 91.0 | -41.0 [-50.0, -32.0] | 0/41 | 0.000 | 0.000 |
| t fastv R2 | 89 | 39.3 | 84.3 | -44.9 [-56.2, -32.6] | 3/43 | 0.000 | 0.000 |
| t random W2 | 100 | 37.0 | 91.0 | -54.0 [-64.0, -44.0] | 1/55 | 0.000 | 0.000 |
| t random R2 | 89 | 23.6 | 84.3 | -60.7 [-70.8, -50.6] | 0/54 | 0.000 | 0.000 |
| i fastv W1 | 93 | 53.8 | 87.1 | -33.3 [-44.1, -22.6] | 2/33 | 0.000 | 0.000 |
| i fastv R1 | 94 | 80.2 | 83.4 | -3.2 [-8.3, 1.4] | 3/6 | 0.508 | 0.508 |
| i fastv W2 | 99 | 56.6 | 80.8 | -24.2 [-34.3, -14.1] | 3/27 | 0.000 | 0.000 |
| i fastv R2 | 90 | 32.2 | 68.9 | -36.7 [-47.8, -25.6] | 3/36 | 0.000 | 0.000 |
| i random W1 | 93 | 71.0 | 87.1 | -16.1 [-26.9, -5.4] | 6/21 | 0.006 | 0.012 |
| i random R1 | 94 | 67.8 | 83.4 | -15.6 [-24.3, -7.8] | 5/20 | 0.004 | 0.012 |
| i random W2 | 99 | 33.3 | 80.8 | -47.5 [-58.6, -36.4] | 3/50 | 0.000 | 0.000 |
| i random R2 | 90 | 33.3 | 68.9 | -35.6 [-45.6, -25.6] | 0/32 | 0.000 | 0.000 |

Floor (Thinking, full − blank): W2 91.0, R2 84.3 points.
ΔW2 − ΔR2 (Thinking): 3.9 [-10.9, 18.8] points.
Instruct's W2 loss − Thinking's W2 loss (same items, n = 99): -17.2 [-29.3, -5.1] points.


## Scorer

Rows scored by an older scorer version were scored again with version 2 from their outputs (eval/wherewhat_scoring.py, version history), so every condition here is read with one scorer.

| run | rows | scored again | score changed | no outputs (kept as stored) |
|---|---|---|---|---|
| `E016-where-what-floor/i-chartqa-blank` | 100 | 100 | 0 | 0 |
| `E016-where-what-floor/i-chartqa-full` | 100 | 200 | 2 | 0 |
| `E016-where-what-floor/i-textvqa-blank` | 100 | 100 | 0 | 0 |
| `E016-where-what-floor/i-textvqa-full` | 100 | 200 | 0 | 0 |
| `E016-where-what-floor/t-chartqa-blank` | 100 | 200 | 0 | 0 |
| `E016-where-what-floor/t-chartqa-full` | 100 | 200 | 14 | 0 |
| `E016-where-what-floor/t-textvqa-blank` | 100 | 100 | 0 | 0 |
| `E016-where-what-floor/t-textvqa-full` | 100 | 100 | 0 | 0 |
| `E018-where-what-h2-reasoning/i-chartqa-fastv` | 100 | 100 | 0 | 0 |
| `E018-where-what-h2-reasoning/i-chartqa-random` | 100 | 100 | 2 | 0 |
| `E018-where-what-h2-reasoning/i-textvqa-fastv` | 100 | 100 | 0 | 0 |
| `E018-where-what-h2-reasoning/i-textvqa-random` | 100 | 100 | 0 | 0 |
| `E018-where-what-h2-reasoning/t-chartqa-fastv` | 100 | 100 | 5 | 0 |
| `E018-where-what-h2-reasoning/t-chartqa-random` | 100 | 100 | 3 | 0 |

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
