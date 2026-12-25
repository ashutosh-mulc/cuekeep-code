# E019 exploratory follow-ups (not pre-registered; decide nothing)

100 RefCOCO and 100 TextVQA items, Qwen3-VL-4B-Thinking. Every pruned condition gives the model about 25 % of the
image tokens. p values are exact sign tests and are not adjusted for the number of comparisons.

## A. Five ways to spend the same 25 %

| condition | RefCOCO | minus Full [95 % CI] | TextVQA | minus Full [95 % CI] |
|---|---|---|---|---|
| full | 88.0 |  | 77.0 |  |
| fastv | 61.0 | -27.0 [-37.0, -17.0] | 77.5 | +0.5 [-4.1, +5.1] |
| random | 69.0 | -19.0 [-27.0, -11.0] | 56.9 | -20.1 [-29.4, -10.9] |
| divprune | 73.0 | -15.0 [-23.0, -7.0] | 74.7 | -2.3 [-6.9, +1.9] |
| divprune-k0 | 73.0 | -15.0 [-23.0, -7.0] | 72.5 | -4.5 [-9.8, +0.3] |
| downsample | 80.0 | -8.0 [-14.0, -2.0] | 68.9 | -8.1 [-15.3, -1.2] |

| task | comparison | points [95 % CI] | items better / worse | p |
|---|---|---|---|---|
| RefCOCO | divprune − random | +4.0 [-6.0, +15.0] | 17 / 13 | 0.58 |
| RefCOCO | downsample − random | +11.0 [+2.0, +20.0] | 17 / 6 | 0.035 |
| RefCOCO | downsample − divprune | +7.0 [-2.0, +16.0] | 14 / 7 | 0.19 |
| RefCOCO | divprune − divprune-k0 | +0.0 [-3.0, +3.0] | 1 / 1 | 1 |
| RefCOCO | downsample − fastv-rerun | +18.0 [+8.0, +28.0] | 24 / 6 | 0.0014 |
| RefCOCO | divprune − fastv-rerun | +11.0 [+1.0, +21.0] | 20 / 9 | 0.061 |
| TextVQA | divprune − random | +17.8 [+8.3, +27.3] | 25 / 6 | 0.00088 |
| TextVQA | downsample − random | +12.0 [+3.1, +21.1] | 20 / 9 | 0.061 |
| TextVQA | downsample − divprune | -5.8 [-13.2, +1.6] | 7 / 16 | 0.093 |
| TextVQA | divprune − divprune-k0 | +2.2 [+0.0, +5.2] | 3 / 0 | 0.25 |
| TextVQA | downsample − fastv-rerun | -9.5 [-16.8, -2.6] | 4 / 17 | 0.0072 |
| TextVQA | divprune − fastv-rerun | -3.7 [-10.0, +2.2] | 5 / 9 | 0.42 |

## B. RefCOCO with a stricter box overlap

| condition | IoU ≥ 0.3 | IoU ≥ 0.5 (the metric) | IoU ≥ 0.7 | mean IoU |
|---|---|---|---|---|
| full | 91 | 88 | 83 | 0.808 |
| fastv | 76 | 61 | 41 | 0.543 |
| random | 79 | 69 | 45 | 0.569 |
| divprune | 84 | 73 | 47 | 0.598 |
| divprune-k0 | 83 | 73 | 49 | 0.598 |
| downsample | 86 | 80 | 68 | 0.707 |

- At IoU ≥ 0.7, downsample − divprune: +21.0 [+9.0, +33.0] points.
- At IoU ≥ 0.7, downsample − fastv: +27.0 [+16.0, +38.0] points.
- At IoU ≥ 0.7, divprune − fastv: +6.0 [-6.0, +18.0] points.
- At IoU ≥ 0.7, divprune − random: +2.0 [-11.0, +15.0] points.
- At IoU ≥ 0.7, downsample − full: -15.0 [-23.0, -7.0] points.

## C. Task by method (RefCOCO difference minus TextVQA difference, points)

| comparison | value [95 % CI] |
|---|---|
| downsample − fastv | +27.6 [+15.3, +40.4] |
| divprune − fastv | +14.8 [+2.8, +27.3] |
| fastv − full | -27.5 [-38.4, -16.8] |
| downsample − full | +0.1 [-9.2, +9.4] |
| divprune − full | -12.7 [-21.8, -3.7] |
| random − full | +1.1 [-11.3, +13.4] |

## D. How firm the verdict is

G20's two rules, applied to items drawn again with replacement. RefCOCO recovery must be at least 0.5 and TextVQA at
least FastV − 3 points.

| method | recovery [95 % CI] | draws with recovery ≥ 0.5 | draws within 3 points on TextVQA | draws that meet both |
|---|---|---|---|---|
| random | 0.30 [-0.11, 0.57] | 9 % | 0 % | 0 % |
| divprune | 0.44 [0.08, 0.71] | 38 % | 53 % | 20 % |
| downsample | 0.70 [0.43, 0.91] | 95 % | 7 % | 6 % |

DivPrune or Downsample meets both rules in 24 % of the draws. Random was not a method of the gate and is shown for scale.

## E. Items solved by either of two runs (an upper bound, not a method)

The best of two runs is higher than one run by luck alone, so FastV with its own rerun is the reference.

| pair | RefCOCO | TextVQA |
|---|---|---|
| fastv or fastv-rerun | 62.0 | 78.4 |
| fastv or random | 79.0 | 80.7 |
| fastv or downsample | 86.0 | 81.7 |
| divprune or downsample | 87.0 | 80.3 |
| full or full-rerun | 89.0 | 77.0 |

## F. RefCOCO by size of the gold box

Thirds by share of the image (cuts at 0.113 and 0.200), n = 33 / 33 / 34.

| condition | small | middle | large |
|---|---|---|---|
| full | 85 | 91 | 88 |
| fastv | 48 | 58 | 76 |
| random | 61 | 58 | 88 |
| divprune | 58 | 79 | 82 |
| downsample | 67 | 85 | 88 |

## G. Trace length

| condition | task | median length ratio to Full | at least 2x longer | cap hits | items lost to Full | of them, cap hits |
|---|---|---|---|---|---|---|
| full-rerun | RefCOCO | 1.00 | 2 | 1 | 1 | 0 |
| fastv | RefCOCO | 1.19 | 15 | 2 | 30 | 2 |
| random | RefCOCO | 1.35 | 24 | 2 | 20 | 1 |
| divprune | RefCOCO | 1.23 | 20 | 4 | 17 | 3 |
| divprune-k0 | RefCOCO | 1.24 | 26 | 6 | 17 | 3 |
| downsample | RefCOCO | 1.17 | 10 | 1 | 9 | 1 |
| full-rerun | TextVQA | 1.00 | 3 | 1 | 0 | 0 |
| fastv | TextVQA | 1.00 | 8 | 3 | 4 | 1 |
| random | TextVQA | 1.29 | 29 | 7 | 25 | 5 |
| divprune | TextVQA | 1.04 | 17 | 1 | 5 | 0 |
| divprune-k0 | TextVQA | 1.05 | 17 | 4 | 7 | 2 |
| downsample | TextVQA | 1.07 | 18 | 3 | 15 | 1 |

## H. TextVQA items where Downsample scores below FastV

| item | most common gold | Downsample | FastV | Downsample hit the cap |
|---|---|---|---|---|
| textvqa-1163 | monday | WILDCAT | MONDAY |  |
| textvqa-1222 | 6:45 | 10:15 | 10:45 |  |
| textvqa-1596 | jz | IZ | jz |  |
| textvqa-1643 | world-class | classical | classical music |  |
| textvqa-1758 | chocolate cookie | Chocolate | Chocolate Cookie |  |
| textvqa-1790 | twins | PUMA | TWINS |  |
| textvqa-2295 | 11:05 pm | 11:58 PM | 11:05 PM |  |
| textvqa-2333 | i | None | I | yes |
| textvqa-3237 | votes for women | NOLES FOR WOMEN | VOTES FOR WOMEN |  |
| textvqa-3458 | brute | UNITE | BRUTE |  |
| textvqa-3965 | go west! | Gowalla | GoWest! |  |
| textvqa-4209 | dover | norfolkline | DOVER |  |
| textvqa-436 | brugal | BREED | BRUGAL |  |
| textvqa-4566 | jet star imperial | JET STAR | JET STAR IMPERIAL |  |
| textvqa-523 | clear cooler | Glacial Cooler | beer |  |
| textvqa-727 | bernol ct, new bolton ct | Brant, CT New Britain, CT | Bristol, CT New Britain, CT |  |
| textvqa-769 | fastpitch | Dirt | FASTPITCH |  |
