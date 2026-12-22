# E017 exploratory follow-ups (not pre-registered; decide nothing)

n = 100 RefCOCO and 100 TextVQA items; Full is E016's run on the same items. Both pruned conditions keep
25 % of the image tokens from layer 2 (measured visible share 0.249 to 0.250 on every item).

## A. Failure anatomy on RefCOCO (IoU of the wrong box with the gold box)

| condition, items | n | unparsed | IoU = 0 | 0 < IoU < 0.25 | 0.25 <= IoU < 0.5 |
|---|---|---|---|---|---|
| full, all wrong | 12 | 0 | 5 | 3 | 4 |
| fastv, all wrong | 39 | 3 | 8 | 12 | 16 |
| fastv, full right and fastv wrong | 30 | 3 | 6 | 7 | 14 |
| random, all wrong | 31 | 2 | 8 | 5 | 16 |
| random, full right and random wrong | 20 | 1 | 5 | 4 | 10 |

## B. Kept share of the gold box and correctness (RefCOCO)

Mean share of the gold box's cells kept, on items the condition gets right / wrong. Interior = cells wholly
inside the box. Box thirds are by the box's share of the image (same cut points for both conditions).

| condition | interior, right / wrong | whole box, right / wrong | small boxes | middle | large |
|---|---|---|---|---|---|
| fastv | 0.232 / 0.143 | 0.293 / 0.184 | 0.42 (n=16) / 0.19 (n=17) | 0.27 (n=19) / 0.18 (n=14) | 0.23 (n=26) / 0.19 (n=8) |
| random | 0.252 / 0.259 | 0.255 / 0.240 | 0.28 (n=20) / 0.24 (n=13) | 0.23 (n=19) / 0.24 (n=14) | 0.25 (n=30) / 0.26 (n=4) |

Does more coverage of the gold box go with keeping an item the full model solves?

- fastv: AUROC 0.79 [0.68, 0.89] on the 88 items Full gets right (30 lost; mean whole-box share kept 0.296 vs lost 0.172).
- random: AUROC 0.55 [0.39, 0.70] on the 88 items Full gets right (20 lost; mean whole-box share kept 0.253 vs lost 0.238).

## C. Trace length under pruning (paired with Full)

| condition | median length ratio | items at least 2x longer | cap hits (Full) | lost items that hit the cap |
|---|---|---|---|---|
| refcoco-fastv | 1.19 | 15 | 2 (0) | 2 of 30 |
| refcoco-random | 1.35 | 24 | 2 (0) | 1 of 20 |
| textvqa-fastv | 1.00 | 8 | 3 (1) | 1 of 4 |
| textvqa-random | 1.29 | 29 | 7 (1) | 5 of 25 |

## D. Reproducibility on short traces (E016's smoke rerun)

| condition | items | same answer | same length |
|---|---|---|---|
| i-chartqa-full | 3 | 3 | 3 |
| i-refcoco-full | 3 | 3 | 3 |
| t-chartqa-full | 3 | 3 | 1 |
| t-countbench-full | 3 | 3 | 3 |
| t-refcoco-full | 3 | 3 | 3 |
| t-textvqa-full | 3 | 3 | 2 |

18 of 18 answers reproduce. A handful of items cannot set a floor. They only say that the
13 % rerun floor measured on MathVerse's long traces need not carry over to traces of a few hundred tokens.

## E. FastV against random selection, paired per item

| task | FastV - random, pts [95% CI] | items FastV better / worse | p (exact sign) |
|---|---|---|---|
| refcoco | -8.0 [-18.0, +2.0] | 10 / 18 | 0.18 |
| textvqa | +20.6 [+11.7, +29.6] | 27 / 4 | 3.4e-05 |

## F. Shared and selection-specific losses on RefCOCO

Of the 88 items Full gets right, FastV loses 30 and random loses 20; 13 are lost under both, where
independent losses would share 6.8 (P(overlap ≥ 13) = 0.0014, hypergeometric).

| group | items | median gold box, share of image | FastV: share of the box kept | random: share kept |
|---|---|---|---|---|
| lost under both | 13 | 0.123 | 0.198 | 0.246 |
| FastV only | 17 | 0.138 | 0.153 | 0.251 |
| random only | 7 | 0.113 | 0.368 | 0.223 |
| kept under both | 51 | 0.197 | 0.286 | 0.254 |

## G. Task by selection (change on RefCOCO − change on TextVQA, points)

| selection | RefCOCO change − TextVQA change [95% CI] |
|---|---|
| fastv | -27.5 [-38.5, -17.0] |
| random | +1.1 [-11.4, +13.2] |
| fastv − random | -28.6 [-42.3, -15.4] |

Random selection costs both tasks about the same. The where/what asymmetry belongs to FastV's selection.

## H. RefCOCO at other IoU thresholds, and box geometry

| measure | Full | FastV | random | FastV − Full [95% CI] | random − Full | FastV − random |
|---|---|---|---|---|---|---|
| Acc@IoU≥0.3 | 91 | 76 | 79 | -15.0 [-24.0, -7.0] | -12.0 [-20.0, -4.0] | -3.0 [-14.0, +7.0] |
| Acc@IoU≥0.5 | 88 | 61 | 69 | -27.0 [-37.0, -17.0] | -19.0 [-27.0, -11.0] | -8.0 [-18.0, +2.0] |
| Acc@IoU≥0.7 | 83 | 41 | 45 | -42.0 [-52.0, -32.0] | -38.0 [-49.0, -28.0] | -4.0 [-16.0, +8.0] |
| mean IoU | 0.808 | 0.543 | 0.569 | -0.265 [-0.330, -0.203] | -0.240 [-0.296, -0.185] | -0.026 [-0.094, +0.042] |

| condition | parsed | median IoU | lower quartile IoU | median box area / gold area |
|---|---|---|---|---|
| full | 100 | 0.92 | 0.81 | 0.98 |
| fastv | 97 | 0.60 | 0.36 | 0.87 |
| random | 98 | 0.68 | 0.46 | 0.95 |

Both selections blur the boxes the model draws, also on items still scored correct. On all 100 items FastV
cannot be told apart from random on locating at any threshold. (On the 88 items Full solves, the README's
item-level filter puts FastV − random at −11.4 [−21.6, −1.1] at IoU 0.5, a lead rather than a finding.)

## I. Agreement with Full

| condition | same answer as Full | items whose score changed |
|---|---|---|
| textvqa-fastv | 82 of 100 (normalised text) | 11 |
| textvqa-random | 60 of 100 (normalised text) | 30 |
| refcoco-fastv | 64 of 100 (box IoU with Full's ≥ 0.5) | 33 |
| refcoco-random | 73 of 100 (box IoU with Full's ≥ 0.5) | 21 |

## J. Traces that say the named object is not in the image (RefCOCO)

A fixed phrase list (`ABSENT` above) over the thinking part; every match below was read by hand.

| condition | traces with a match | among wrong answers | among right answers |
|---|---|---|---|
| full | 0 | 0 of 12 | 0 of 88 |
| fastv | 5 | 5 of 39 | 0 of 61 |
| random | 1 | 1 of 31 | 0 of 69 |

| condition | item | score | share of the box kept | context |
|---|---|---|---|---|
| fastv | refcoco-1592 | 0 | 0.17 | …re Person B and Person D, both to the right of the phone.  Therefore, there is no guy in blue polo to the left o… |
| fastv | refcoco-2702 | 0 | 0.15 | … The question is asking for the "black shirt" but wait, in the image, there's no one wearing a black shirt. Let… |
| fastv | refcoco-3712 | 0 | 0.17 | …hite SUV is a hatchback maybe, and the red one is an SUV. Wait, maybe there's no brown stationwagen here. Wait,… |
| fastv | refcoco-5546 | 0 | 0.13 | …don't see a white shirt. Wait, maybe the user meant "white shirt" but there's no white shirt. Wait, maybe "plai… |
| fastv | refcoco-7076 | 0 | 0.17 | … image, there's a player with a green jersey. Wait, maybe "orange" is not present. Wait, no, maybe I misread. W… |
| random | refcoco-7544 | 0 | 0.25 | …g. But as a task, we need to find the region for the boy on right. If there is no boy on the right, but the adul… |

## K. Wall time and tokens (for planning G19 to G21)

| condition | run seconds | output tokens | tokens per second | capped traces | share of tokens in capped traces |
|---|---|---|---|---|---|
| t-refcoco-full | 933 | 23217 | 25.1 | 0 | 0.00 |
| t-textvqa-full | 1176 | 19868 | 17.0 | 1 | 0.41 |
| t-refcoco-fastv | 3045 | 55977 | 18.4 | 2 | 0.29 |
| t-refcoco-random | 2967 | 54043 | 18.3 | 2 | 0.30 |
| t-textvqa-fastv | 2409 | 36126 | 15.1 | 3 | 0.68 |
| t-textvqa-random | 3630 | 74203 | 20.5 | 7 | 0.77 |

E017's four conditions ran together in 1.0 h of wall time; E016's analysis estimated 0.3 h from Full's seconds per item. Tokens per second are close to Full's: the pruned runs
take longer because they write more tokens, most of them in the few traces that reach the 8,192-token cap.
E016's estimates for the later gates (G19 0.5 h, G20 0.7 h, G21 0.4 h) are likely low by a similar factor.
