## G22: does DSTP's score drop follow the answer-flip rate over the image cutoff?

Primary: rvis_cos/1, window W = 32, response = direction × (mean over [t, t+W) − mean over [t−W, t)). AUROC = P(masked response > unmasked rerun's). Flip = the answer differs from G11's full run (E013's definition). Pools: early λ ∈ [0.02, 0.05, 0.1], late λ ∈ [0.5, 0.75].

| | early | late | early − late |
|---|---|---|---|
| AUROC | 0.47 | 0.50 | -0.02 [-0.07, 0.02] |
| answers changed | 49.4 % | 16.3 % | 33.1 pts |

**G22 verdict: flat**.

### AUROC by cutoff λ and window W (reported)

| λ | answers changed | W=8 | W=16 | W=32 | W=64 | W=128 | W=max |
|---|---|---|---|---|---|---|---|
| 0 | 68.7 % | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.02 | 62.7 % | 0.51 (n=83) | 0.51 (n=75) | 0.49 (n=57) | 0.52 (n=32) | 0.52 (n=5) | 0.49 (n=83) |
| 0.05 | 50.6 % | 0.47 (n=83) | 0.46 (n=83) | 0.47 (n=79) | 0.48 (n=62) | 0.47 (n=36) | 0.47 (n=83) |
| 0.1 | 34.9 % | 0.50 (n=83) | 0.52 (n=83) | 0.47 (n=83) | 0.51 (n=79) | 0.51 (n=62) | 0.49 (n=83) |
| 0.15 | 22.9 % | 0.54 (n=83) | 0.53 (n=83) | 0.49 (n=83) | 0.52 (n=83) | 0.50 (n=74) | 0.50 (n=83) |
| 0.25 | 16.9 % | 0.57 (n=83) | 0.52 (n=83) | 0.51 (n=83) | 0.51 (n=83) | 0.52 (n=80) | 0.52 (n=83) |
| 0.5 | 18.1 % | 0.46 (n=78) | 0.48 (n=78) | 0.51 (n=78) | 0.53 (n=77) | 0.49 (n=77) | 0.49 (n=77) |
| 0.75 | 14.5 % | 0.47 (n=65) | 0.45 (n=64) | 0.48 (n=64) | 0.49 (n=63) | 0.52 (n=59) | 0.52 (n=59) |

Spearman correlation of AUROC(λ) with the flip rate over λ (W = 32): -0.39.

### Other signals at the primary window (reported)

| signal | early AUROC | late AUROC |
|---|---|---|
| entropy | 0.52 | 0.47 |
| key_mass/1 | 0.55 | 0.54 |
| key_mass/18 | 0.53 | 0.64 |
| key_mass/35 | 0.49 | 0.53 |
| rvis_cos/1 | 0.48 | 0.50 |
| rvis_cos/18 | 0.43 | 0.55 |
| rvis_cos/35 | 0.45 | 0.54 |

Per trace (λ ≤ 0.15): does the masked trace's response separate flipped answers from unflipped ones? AUROC 0.52 (flipped n = 122, unflipped n = 180).
MathVerse scorer version 3. Verdicts that differ from the ones given at run time: 0.


Runs used:
- sweep: runs/E021-early-cutoff-detector-window-sweep/sweep
- vd/img-f02: runs/E021-early-cutoff-detector-window-sweep/img-f02
- vd/img-f05: runs/E021-early-cutoff-detector-window-sweep/img-f05
- vd/img-f10: runs/E021-early-cutoff-detector-window-sweep/img-f10
- vd/img-f15: runs/E021-early-cutoff-detector-window-sweep/img-f15
