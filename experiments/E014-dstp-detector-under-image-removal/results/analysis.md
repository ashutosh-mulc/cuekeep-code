## G15: does DSTP's detection score react when the image is hidden? (E013's step logs)

Unit = one problem at one mask fraction (0.25, 0.5, 0.75): the trace with the image hidden from step t, and E013's unmasked rerun (`full`) at the same t. Response = direction × (mean over [t, t+128) − mean over [t−128, t)), within each trace; direction −1 for the RVIS score (DSTP fires when it falls), +1 for the attention mass on the image and for entropy. AUROC = P(masked response > unmasked response) over all pairs of units; CIs resample problems (2,000 times).

Units used: 216 on 83 problems; not used: mask_never_fired 17, mask_too_early 3, masked_trace_too_short 7, unmasked_trace_too_short 6.

| signal | n | AUROC [95% CI] | mean response, masked | unmasked | paired difference [95% CI] | reading |
|---|---|---|---|---|---|---|
| rvis_cos/1 (primary) | 216 | 0.507 [0.485, 0.527] | +0.0037 | +0.0032 | +0.0005 [-0.0009, +0.0018] | no_reaction |
| rvis_cos/18 | 216 | 0.477 [0.435, 0.522] | -0.0069 | -0.0055 | -0.0014 [-0.0037, +0.0014] | no_reaction |
| rvis_cos/35 | 216 | 0.515 [0.470, 0.557] | +0.0025 | +0.0009 | +0.0016 [-0.0029, +0.0059] | no_reaction |
| key_mass/1 | 216 | 0.567 [0.528, 0.605] | -0.0001 | -0.0003 | +0.0002 [+0.0001, +0.0004] | no_reaction |
| key_mass/18 | 216 | 0.620 [0.576, 0.664] | +0.0003 | -0.0073 | +0.0076 [+0.0048, +0.0106] | weak |
| key_mass/35 | 216 | 0.493 [0.456, 0.531] | -0.0005 | -0.0004 | -0.0000 [-0.0001, +0.0001] | no_reaction |
| entropy | 216 | 0.468 [0.425, 0.516] | -0.0172 | -0.0065 | -0.0107 [-0.0335, +0.0125] | no_reaction |

Rule (pre-registered, on rvis_cos/1): AUROC ≥ 0.7 and the paired difference's CI above 0 → reacts; AUROC ≤ 0.3 and the CI below 0 → reacts_opposite; |AUROC − 0.5| < 0.1 → no_reaction; otherwise weak. **Verdict: no_reaction** (AUROC 0.507). `gate/pass` = reacts. The other rows are reported, not deciding.

**Secondary (reported):** DSTP's trigger simulated on rvis_cos/1 (τ 0.75, L 20) fires in [t, t+128) in 82.4 % of masked traces (hits) and 82.4 % of unmasked ones (false alarms): difference +0.0 points [-3.6, 3.7]. Share of steps below τ, after − before: masked +1.0 points, unmasked +0.7.

| subset | n | AUROC (primary) |
|---|---|---|
| mask from 0.25 | 80 | 0.516 |
| mask from 0.5 | 77 | 0.495 |
| mask from 0.75 | 59 | 0.518 |
| both windows inside thinking (before `</think>`) | 160 | 0.513 |

Profile of rvis_cos/1 around t (mean over units; bins of 32 steps):

| steps from t | masked | unmasked | n |
|---|---|---|---|
| [-256, -224) | 0.8485 | 0.8466 | 199 |
| [-224, -192) | 0.8500 | 0.8476 | 208 |
| [-192, -160) | 0.8509 | 0.8508 | 214 |
| [-160, -128) | 0.8465 | 0.8484 | 215 |
| [-128, -96) | 0.8507 | 0.8509 | 216 |
| [-96, -64) | 0.8517 | 0.8521 | 216 |
| [-64, -32) | 0.8492 | 0.8489 | 216 |
| [-32, +0) | 0.8474 | 0.8474 | 216 |
| [+0, +32) | 0.8468 | 0.8468 | 216 |
| [+32, +64) | 0.8453 | 0.8460 | 216 |
| [+64, +96) | 0.8480 | 0.8490 | 216 |
| [+96, +128) | 0.8442 | 0.8446 | 216 |
| [+128, +160) | 0.8427 | 0.8409 | 213 |
| [+160, +192) | 0.8441 | 0.8456 | 209 |
| [+192, +224) | 0.8401 | 0.8407 | 202 |
| [+224, +256) | 0.8379 | 0.8399 | 197 |

**Selectivity (reported):** DSTP's trigger simulated on rvis_cos/1 over whole traces. G11's DSTP (score over FastV's retained tokens) fired 15 times per 1,000 tokens on Vision Dominant (median).

| condition | traces | triggers per 1,000 steps, median | steps below τ, median % | traces with a trigger % |
|---|---|---|---|---|
| full | 83 | 17.4 | 4.9 | 95.2 |
| img-f25 | 83 | 17.5 | 5.2 | 98.8 |
| img-f50 | 83 | 17.7 | 5.4 | 96.4 |
| img-f75 | 83 | 18.2 | 6.2 | 96.4 |
| img-f0 | 83 | 16.3 | 3.9 | 96.4 |
| fastv33 | 83 | 16.9 | 5.3 | 96.4 |
| vo-img-f0 | 85 | 31.7 | 15.3 | 100.0 |

Per problem: the unmasked trace's trigger rate separates the problems whose answer the image cut from 0 changes (54) from the rest (29) with AUROC 0.516 (0.5 = chance).

Runs used:
- summary: runs/E014-dstp-detector-under-image-removal/summary
