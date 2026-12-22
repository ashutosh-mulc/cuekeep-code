<!-- Generated 2026-12-22 on the laptop by `./ck analyze E016 --no-write` (the section after 'Filtered readout'), from the decoded server runs in runs/E016-where-what-floor/. Not the gate's decision: the gate is decided on all items in analysis.md. -->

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
