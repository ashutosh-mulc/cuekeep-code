## G18 (H1): does FastV keep *what* but lose *where* in the thinking model? (W1 RefCOCO, R1 TextVQA)

Rule: H1 holds if FastV − Full ≤ −15 points on W1 and ≥ −3 on R1; if the W1 loss is below 10 points, stop (negative result); otherwise borderline.

| comparison | n | a | b | a − b, pts [95% CI] | items a > b / a < b | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|
| fastv W1 | 100 | 61.0 | 88.0 | -27.0 [-37.0, -17.0] | 3/30 | 0.000 | 0.000 |
| fastv R1 | 100 | 77.5 | 77.0 | 0.5 [-4.1, 5.0] | 7/4 | 0.549 | 0.549 |
| random W1 | 100 | 69.0 | 88.0 | -19.0 [-27.0, -11.0] | 1/20 | 0.000 | 0.000 |
| random R1 | 100 | 56.9 | 77.0 | -20.1 [-29.2, -10.9] | 5/25 | 0.000 | 0.001 |
| fastv − random W1 | 100 | 61.0 | 69.0 | -8.0 [-18.0, 2.0] | 10/18 | 0.185 | 0.370 |

| condition | n | score | tokens mean / median | hit cap | thinking closed | answer parsed | visible visual share | s per item |
|---|---|---|---|---|---|---|---|---|
| t-refcoco-full | 100 | 88.0 | 232 / 164 | 0.0 % | 100.0 % | 100.0 % | 1.000 | 9 |
| t-textvqa-full | 100 | 77.0 | 199 / 78 | 1.0 % | 99.0 % | 99.0 % | 1.000 | 12 |
| t-refcoco-fastv | 100 | 61.0 | 560 / 206 | 2.0 % | 98.0 % | 97.0 % | 0.250 | 30 |
| t-textvqa-fastv | 100 | 77.5 | 361 / 85 | 3.0 % | 97.0 % | 97.0 % | 0.250 | 24 |
| t-refcoco-random | 100 | 69.0 | 540 / 227 | 2.0 % | 98.0 % | 98.0 % | 0.250 | 30 |
| t-textvqa-random | 100 | 56.9 | 742 / 114 | 7.0 % | 93.0 % | 93.0 % | 0.250 | 36 |

RefCOCO boxes against Full's (0–1000 coordinates; edge shifts in ‰ of the image side, + = right/down, by the vertical third of Full's box centre):

| condition | n | median IoU with Full | median area ratio | third | n | left | top | right | bottom |
|---|---|---|---|---|---|---|---|---|---|
| t-refcoco-fastv | 97 | 0.695 | 0.920 | top | 9 | 46.7 | 105.4 | 71.4 | 66.2 |
| | | | | middle | 67 | -28.7 | 3.5 | -50.9 | -28.6 |
| | | | | bottom | 21 | 32.7 | -63.3 | 18.9 | -6.6 |
| t-refcoco-random | 98 | 0.686 | 0.981 | top | 9 | 9.1 | 8.4 | 0.4 | -12.1 |
| | | | | middle | 68 | -7.9 | -18.0 | 13.6 | -26.9 |
| | | | | bottom | 21 | -46.4 | -32.5 | -20.0 | -5.7 |

Kept-token map on RefCOCO: mean share of the GT box's cells kept (interior, border ring, outside the box). Prediction: FastV keeps the interior and drops the border; DivPrune keeps both.

| condition | items (ring / interior) | interior | border ring | outside | items with interior > border |
|---|---|---|---|---|---|
| t-refcoco-fastv | 100 / 100 | 0.197 | 0.312 | 0.260 | 22.0 % |
| t-refcoco-random | 100 / 100 | 0.254 | 0.248 | 0.251 | 50.0 % |

**G18 verdict: holds** (passes). H1 holds: FastV loses where and keeps what in the thinking model; G19 next.

Runs used:
- t-refcoco-fastv: runs/E017-where-what-h1-split/t-refcoco-fastv
- t-refcoco-random: runs/E017-where-what-h1-split/t-refcoco-random
- t-textvqa-fastv: runs/E017-where-what-h1-split/t-textvqa-fastv
- t-textvqa-random: runs/E017-where-what-h1-split/t-textvqa-random
