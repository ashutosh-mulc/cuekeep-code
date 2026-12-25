## G20 (H3): is the *where* loss a selection problem or a budget problem?

Rule: a selection problem if one method recovers ≥ 0.5 of FastV's loss on W1 (recovery = (method − FastV) / (Full − FastV)) while staying within 3 points of FastV on R1 (method ≥ FastV − tolerance). A W cell where FastV lost nothing gives no recovery.

| method | W1 recovery | R1 vs FastV, pts | visible share (FastV) | meets the rule |
|---|---|---|---|---|
| divprune | 0.44 | -2.8 | 0.250 (0.250) | no |
| downsample | 0.70 | -8.6 | 0.253 (0.250) | no |
| divprune-k0 | 0.44 | -5.0 | 0.250 (0.250) | reported only |

| comparison | n | a | b | a − b, pts [95% CI] | items a > b / a < b | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|
| divprune − fastv W1 | 100 | 73.0 | 61.0 | 12.0 [2.0, 23.0] | 21/9 | 0.043 | 0.171 |
| divprune − fastv R1 | 100 | 74.7 | 77.5 | -2.8 [-9.2, 3.5] | 6/9 | 0.607 | 0.607 |
| downsample − fastv W1 | 100 | 80.0 | 61.0 | 19.0 [9.0, 29.0] | 25/6 | 0.001 | 0.005 |
| downsample − fastv R1 | 100 | 68.9 | 77.5 | -8.6 [-16.3, -1.2] | 5/17 | 0.017 | 0.085 |
| divprune-k0 − fastv W1 | 100 | 73.0 | 61.0 | 12.0 [2.0, 23.0] | 21/9 | 0.043 | 0.171 |
| divprune-k0 − fastv R1 | 100 | 72.5 | 77.5 | -5.0 [-11.6, 1.3] | 5/11 | 0.210 | 0.420 |

| condition | n | score | tokens mean / median | hit cap | thinking closed | answer parsed | visible visual share | s per item |
|---|---|---|---|---|---|---|---|---|
| t-refcoco-full | 100 | 88.0 | 232 / 164 | 0.0 % | 100.0 % | 100.0 % | 1.000 | 9 |
| t-refcoco-fastv | 100 | 61.0 | 560 / 206 | 2.0 % | 98.0 % | 97.0 % | 0.250 | 30 |
| t-refcoco-divprune | 100 | 73.0 | 643 / 223 | 4.0 % | 96.0 % | 95.0 % | 0.250 | 51 |
| t-refcoco-downsample | 100 | 80.0 | 444 / 185 | 1.0 % | 99.0 % | 98.0 % | 0.254 | 19 |
| t-refcoco-divprune-k0 | 100 | 73.0 | 875 / 222 | 6.0 % | 94.0 % | 94.0 % | 0.250 | 60 |
| t-textvqa-full | 100 | 77.0 | 199 / 78 | 1.0 % | 99.0 % | 99.0 % | 1.000 | 12 |
| t-textvqa-fastv | 100 | 77.5 | 361 / 85 | 3.0 % | 97.0 % | 97.0 % | 0.250 | 24 |
| t-textvqa-divprune | 100 | 74.7 | 248 / 83 | 1.0 % | 99.0 % | 99.0 % | 0.250 | 24 |
| t-textvqa-downsample | 100 | 68.9 | 401 / 86 | 3.0 % | 97.0 % | 97.0 % | 0.251 | 21 |
| t-textvqa-divprune-k0 | 100 | 72.5 | 459 / 83 | 4.0 % | 96.0 % | 96.0 % | 0.250 | 39 |

RefCOCO boxes against Full's (0–1000 coordinates; edge shifts in ‰ of the image side, + = right/down, by the vertical third of Full's box centre):

| condition | n | median IoU with Full | median area ratio | third | n | left | top | right | bottom |
|---|---|---|---|---|---|---|---|---|---|
| t-refcoco-fastv | 97 | 0.695 | 0.920 | top | 9 | 46.7 | 105.4 | 71.4 | 66.2 |
| | | | | middle | 67 | -28.7 | 3.5 | -50.9 | -28.6 |
| | | | | bottom | 21 | 32.7 | -63.3 | 18.9 | -6.6 |
| t-refcoco-divprune | 95 | 0.736 | 1.004 | top | 9 | -30.2 | -8.6 | -66.9 | -31.3 |
| | | | | middle | 66 | -5.0 | -12.7 | 9.8 | -27.5 |
| | | | | bottom | 20 | 18.9 | -63.5 | 36.5 | -21.4 |
| t-refcoco-downsample | 98 | 0.879 | 1.001 | top | 9 | 29.2 | -5.7 | -2.1 | -38.2 |
| | | | | middle | 68 | -3.6 | -6.7 | -8.5 | -10.5 |
| | | | | bottom | 21 | -5.4 | -24.0 | 6.8 | -1.4 |
| t-refcoco-divprune-k0 | 94 | 0.733 | 1.005 | top | 7 | 5.0 | -32.9 | -21.6 | -45.7 |
| | | | | middle | 68 | 2.4 | -14.1 | 16.0 | -22.9 |
| | | | | bottom | 19 | 29.8 | -57.3 | 56.4 | -27.1 |

Kept-token map on RefCOCO: mean share of the GT box's cells kept (interior, border ring, outside the box). Prediction: FastV keeps the interior and drops the border; DivPrune keeps both.

| condition | items (ring / interior) | interior | border ring | outside | items with interior > border |
|---|---|---|---|---|---|
| t-refcoco-fastv | 100 / 100 | 0.197 | 0.312 | 0.260 | 22.0 % |
| t-refcoco-divprune | 100 / 100 | 0.237 | 0.282 | 0.255 | 38.0 % |
| t-refcoco-divprune-k0 | 100 / 100 | 0.237 | 0.282 | 0.255 | 38.0 % |

**G20 verdict: budget**. H3 fails: neither method meets the rule at this budget. Read the recovery and R columns to see which part failed.

## Filtered readout: the items where the image changes the answer

Added 2026-12-22 at the human's request; reported, not the gate's decision. An item is kept for a model and dataset when it is right with the full image and wrong with the gray one in that model's Full and No-image runs (`runs/E016-where-what-floor`), where right means a score ≥ 0.5. The runs cover every item, so the rule can change without a rerun.

| model | cell | dataset | items | right with Full | right with No image | kept | Full read from |
|---|---|---|---|---|---|---|---|
| t | W1 | refcoco | 100 | 88 | 0 | 88 | E023's rerun (unbiased) |
| t | R1 | textvqa | 100 | 80 | 3 | 77 | E023's rerun (unbiased) |
| t | W2 | countbench | 100 | 91 | 0 | 91 | E023's rerun (unbiased) |
| t | R2 | chartqa | 100 | 86 | 11 | 75 | E023's rerun (unbiased) |
| i | W1 | refcoco | 100 | 87 | 7 | 81 | E023's rerun (unbiased) |
| i | R1 | textvqa | 100 | 86 | 6 | 80 | E023's rerun (unbiased) |
| i | W2 | countbench | 100 | 81 | 1 | 80 | E023's rerun (unbiased) |
| i | R2 | chartqa | 100 | 72 | 10 | 62 | E023's rerun (unbiased) |

Kept for both models (the items a Thinking − Instruct comparison uses): refcoco 75, textvqa 70, countbench 78, chartqa 56.

No threshold is applied here (F7, review of 2026-12-22): the gate's rules were set for all items, and a filtered population has other base rates. `image_needed` keeps only items Full got right, so a difference from Full read on that same run is biased toward a loss: a rerun of Full would lose some of them by chance alone. Where E023's rerun of Full exists, Full is read from the rerun (the items are chosen on one run and measured on another), which removes that bias. Differences between two pruned conditions (FastV − Random, a method − FastV) carry no such bias either way.

### G20 (H3): is the *where* loss a selection problem or a budget problem?, on the kept items


| method | W1 recovery | R1 vs FastV, pts | visible share (FastV) | meets the rule |
|---|---|---|---|---|
| divprune | 0.45 | -2.7 | 0.250 (0.250) | no |
| downsample | 0.72 | -10.9 | 0.253 (0.250) | no |
| divprune-k0 | 0.45 | -5.2 | 0.250 (0.250) | reported only |

| comparison | n | a | b | a − b, pts [95% CI] | items a > b / a < b | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|
| divprune − fastv W1 | 88 | 80.7 | 65.9 | 14.8 [3.4, 26.1] | 20/7 | 0.019 | 0.096 |
| divprune − fastv R1 | 77 | 89.5 | 92.2 | -2.7 [-9.6, 3.9] | 3/6 | 0.508 | 0.508 |
| downsample − fastv W1 | 88 | 89.8 | 65.9 | 23.9 [13.6, 35.2] | 25/4 | 0.000 | 0.001 |
| downsample − fastv R1 | 77 | 81.3 | 92.2 | -10.9 [-20.0, -2.1] | 3/13 | 0.021 | 0.096 |
| divprune-k0 − fastv W1 | 88 | 80.7 | 65.9 | 14.8 [3.4, 26.1] | 20/7 | 0.019 | 0.096 |
| divprune-k0 − fastv R1 | 77 | 87.0 | 92.2 | -5.2 [-12.2, 1.3] | 2/7 | 0.180 | 0.359 |


## Scorer

Rows scored by an older scorer version were scored again with version 2 from their outputs (eval/wherewhat_scoring.py, version history), so every condition here is read with one scorer.

| run | rows | scored again | score changed | no outputs (kept as stored) |
|---|---|---|---|---|
| `E016-where-what-floor/i-chartqa-blank` | 100 | 100 | 0 | 0 |
| `E016-where-what-floor/i-chartqa-full` | 100 | 100 | 1 | 0 |
| `E016-where-what-floor/i-textvqa-blank` | 100 | 100 | 0 | 0 |
| `E016-where-what-floor/i-textvqa-full` | 100 | 100 | 0 | 0 |
| `E016-where-what-floor/t-chartqa-blank` | 100 | 100 | 0 | 0 |
| `E016-where-what-floor/t-chartqa-full` | 100 | 100 | 7 | 0 |
| `E016-where-what-floor/t-textvqa-blank` | 100 | 100 | 0 | 0 |
| `E016-where-what-floor/t-textvqa-full` | 100 | 200 | 0 | 0 |
| `E017-where-what-h1-split/t-textvqa-fastv` | 100 | 200 | 0 | 0 |
| `E017-where-what-h1-split/t-textvqa-random` | 100 | 100 | 0 | 0 |

Runs used:
- t-refcoco-divprune: runs/E019-where-what-h3-selection/t-refcoco-divprune
- t-refcoco-divprune-k0: runs/E019-where-what-h3-selection/t-refcoco-divprune-k0
- t-refcoco-downsample: runs/E019-where-what-h3-selection/t-refcoco-downsample
- t-textvqa-divprune: runs/E019-where-what-h3-selection/t-textvqa-divprune
- t-textvqa-divprune-k0: runs/E019-where-what-h3-selection/t-textvqa-divprune-k0
- t-textvqa-downsample: runs/E019-where-what-h3-selection/t-textvqa-downsample
