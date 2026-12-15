# E013 exploratory follow-ups (not pre-registered; decide nothing)

n = 83 Vision Dominant problems; reference for A is G11's full answer, for B and C E013's own full rerun.

| condition | A: changed vs G11 only here / only in full rerun / both (p) | B: changed vs E013 full % | C: accuracy % | C: full right & this wrong / reverse (p) |
|---|---|---|---|---|
| img-f0 | 44 / 1 / 10 (p = 2.6e-12) | 65.1 | 28.9 | 24 / 1 (p = 1.5e-06) |
| img-f25 | 8 / 6 / 5 (p = 0.79) | 21.7 | 49.4 | 7 / 1 (p = 0.07) |
| img-f50 | 6 / 5 / 6 (p = 1) | 18.1 | 53.0 | 5 / 2 (p = 0.45) |
| img-f75 | 3 / 3 / 8 (p = 1) | 12.0 | 55.4 | 2 / 1 (p = 1) |
| fastv33 | 29 / 4 / 7 (p = 1.1e-05) | 47.0 | 37.3 | 19 / 3 (p = 0.00086) |

Full rerun accuracy: 56.6 %.
B has no same-environment noise floor (there is one full rerun), so it cannot be read on its own; D shows that one exists.

## D. Same-environment reproducibility (from the texts)

Pairs that run identical code on identical inputs, greedily, until the earlier mask step t. "Split before t": the two traces already differ before either mask fired.
Retokenized traces with the generated length (less the end token a finished trace drops): 332 of 332.

| pair | n | split before t | split ≥ 20 tokens before t | median split step | median t |
|---|---|---|---|---|---|
| full vs img-f25 | 83 | 64 (77 %) | 64 (77 %) | 196 | 558 |
| full vs img-f50 | 83 | 76 (92 %) | 75 (90 %) | 186 | 1116 |
| full vs img-f75 | 83 | 82 (99 %) | 81 (98 %) | 199 | 1674 |
| img-f25 vs img-f50 | 83 | 67 (81 %) | 66 (80 %) | 178 | 558 |
| img-f25 vs img-f75 | 83 | 69 (83 %) | 68 (82 %) | 183 | 558 |
| img-f50 vs img-f75 | 83 | 77 (93 %) | 77 (93 %) | 185 | 1116 |

Late masks that never fired (trace ended before t, so a pure rerun of full): 17 runs on 14 problems; the answer differs from full in 1 (img-f75 mathverse-1089). These are short traces, so they say little about the floor on long ones.

