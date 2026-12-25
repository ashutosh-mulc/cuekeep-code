# E021: audit and exploratory follow-ups (decided after the results, none changes G22)

## Audit

- 2 %: 83 rows, 0 verdicts differ after rescoring from raw outputs.
- 5 %: 83 rows, 0 verdicts differ after rescoring from raw outputs.
- 10 %: 83 rows, 0 verdicts differ after rescoring from raw outputs.
- 15 %: 83 rows, 0 verdicts differ after rescoring from raw outputs.
- early: 219 units, AUROC 0.475.
- late: 142 units, AUROC 0.498.
- Early minus late: -0.022.

## Accuracy by when the whole image is hidden (83 problems)

Problems were chosen because G11's full trace finished. E013's and E024's runs come from other days.

| image hidden from | median step | accuracy % | hit cap % | visible share | full − this, points [95 % CI] | gained / lost | p | says it cannot see, % |
|---|---|---|---|---|---|---|---|---|
| full |  | 75.9 | 4.8 | 1.000 |  |  |  | 4.8 |
| 0 % | 0 | 30.1 | 20.5 | 0.000 | +45.8 [34.9, 56.6] | 39 / 1 | 7.46e-11 | 79.5 |
| 2 % | 44 | 34.9 | 19.3 | 0.018 | +41.0 [30.1, 51.8] | 36 / 2 | 5.4e-09 | 57.8 |
| 5 % | 111 | 43.4 | 9.6 | 0.044 | +32.5 [21.7, 43.4] | 29 / 2 | 4.63e-07 | 42.2 |
| 10 % | 223 | 57.8 | 12.0 | 0.096 | +18.1 [8.4, 27.7] | 18 / 3 | 0.00149 | 25.3 |
| 15 % | 334 | 66.3 | 9.6 | 0.164 | +9.6 [2.4, 16.9] | 9 / 1 | 0.0215 | 15.7 |
| 25 % | 558 | 68.7 | 9.6 | 0.269 | +7.2 [0.0, 14.5] | 8 / 2 | 0.109 | 14.5 |
| 50 % | 1116 | 69.9 | 8.4 | 0.520 | +6.0 [-1.2, 13.3] | 7 / 2 | 0.18 | 10.8 |
| 75 % | 1674 | 74.7 | 8.4 | 0.727 | +1.2 [-2.4, 4.8] | 2 / 1 | 1 | 9.6 |
| schedule |  | 74.7 | 3.6 | 0.431 | +1.2 [-3.6, 6.0] | 3 / 2 | 1 | 7.2 |
| FastV, schedule's budget |  | 57.8 | 12.0 | 0.418 | +18.1 [8.4, 27.7] | 17 / 2 | 0.000729 | 12.0 |

## Hiding the whole image early against pruning

| a − b | points [95 % CI] | gained / lost | p |
|---|---|---|---|
| schedule − 10 % | +16.9 [7.2, 26.5] | 17 / 3 | 0.00258 |
| schedule − 15 % | +8.4 [0.0, 18.1] | 11 / 4 | 0.118 |
| 10 % − FastV, schedule's budget | +0.0 [-9.6, 9.6] | 8 / 8 | 1 |
| 15 % − FastV, schedule's budget | +8.4 [-1.2, 18.1] | 12 / 5 | 0.143 |
| schedule − FastV, schedule's budget | +16.9 [7.2, 26.5] | 17 / 3 | 0.00258 |

## The closest thing to removing the image at step 256

For each problem, the cutoff run whose mask starts nearest to step 256, kept if it starts between 200 and 400. 

70 problems, median step 250. Accuracy: removed 64.3, schedule 75.7, FastV, schedule's budget 58.6, full 74.3.

| a − b | points [95 % CI] | gained / lost | p |
|---|---|---|---|
| schedule − removed near 256 | +11.4 [2.9, 21.4] | 10 / 2 | 0.0386 |
| removed near 256 − FastV, schedule's budget | +5.7 [-2.9, 14.3] | 7 / 3 | 0.344 |
