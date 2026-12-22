<!-- Generated 2026-12-22 on the laptop by `./ck analyze E017 --no-write` (the section after 'Filtered readout'), from the decoded server runs in runs/E017-where-what-h1-split/ and runs/E016-where-what-floor/. Not the gate's decision: the gate is decided on all items in analysis.md. -->

## Filtered readout: the items where the image changes the answer

Added 2026-12-22 at the human's request; reported, not the gate's decision. An item is kept for a model and dataset when it is right with the full image and wrong with the gray one in that model's Full and No-image runs (`runs/E016-where-what-floor`), where right means a score ≥ 0.5. The runs cover every item, so the rule can change without a rerun.

| model | cell | dataset | items | right with Full | right with No image | kept |
|---|---|---|---|---|---|---|
| t | W1 | refcoco | 100 | 88 | 0 | 88 |
| t | R1 | textvqa | 100 | 80 | 3 | 77 |
| t | W2 | countbench | 100 | 91 | 0 | 91 |
| t | R2 | chartqa | 100 | 79 | 11 | 68 |
| i | W1 | refcoco | 100 | 87 | 7 | 81 |
| i | R1 | textvqa | 100 | 86 | 6 | 80 |
| i | W2 | countbench | 100 | 81 | 1 | 80 |
| i | R2 | chartqa | 100 | 71 | 10 | 61 |

Kept for both models (the items a Thinking − Instruct comparison uses): refcoco 75, textvqa 70, countbench 78, chartqa 49.

With `image_needed`, Full is right on every kept item by construction. So a difference from Full on these items also holds Full's own run-to-run luck: a rerun of Full would lose a few of them. A difference between two pruned conditions (FastV − Random, a method − FastV) does not carry that bias.

### G18 (H1): does FastV keep *what* but lose *where* in the thinking model? (W1 RefCOCO, R1 TextVQA), on the kept items

Rule: H1 holds if FastV − Full ≤ −15 points on W1 and ≥ −3 on R1; if the W1 loss is below 10 points, stop (negative result); otherwise borderline.

| comparison | n | a | b | a − b, pts [95% CI] | items a > b / a < b | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|
| fastv W1 | 88 | 65.9 | 100.0 | -34.1 [-44.3, -23.9] | 0/30 | 0.000 | 0.000 |
| fastv R1 | 77 | 92.2 | 94.5 | -2.3 [-7.3, 1.6] | 3/3 | 1.000 | 1.000 |
| random W1 | 88 | 77.3 | 100.0 | -22.7 [-31.8, -14.8] | 0/20 | 0.000 | 0.000 |
| random R1 | 77 | 64.2 | 94.5 | -30.4 [-40.5, -20.3] | 1/25 | 0.000 | 0.000 |
| fastv − random W1 | 88 | 65.9 | 77.3 | -11.4 [-21.6, -1.1] | 7/17 | 0.064 | 0.128 |

**G18's rule on the kept items: holds** (reported; the gate is decided on all items, above).
