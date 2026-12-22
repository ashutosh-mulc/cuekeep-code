<!-- `./ck analyze E016 --no-write` on the laptop, 2026-12-22, scorer version 2 (decision 0014).
     analysis.md beside it is the server's original, scorer version 1. -->

## G17: does each task need the image? (Full − No image, and trace lengths)

Floor rule (Thinking): keep a dataset only if Full − No image ≥ 20 points. Instruct is reported.

| comparison | n | a | b | a − b, pts [95% CI] | items a > b / a < b | p (exact) | p (Holm) |
|---|---|---|---|---|---|---|---|
| t W1 refcoco: full − blank | 100 | 88.0 | 0.0 | 88.0 [81.0, 94.0] | 88/0 | 0.000 | 0.000 |
| t R1 textvqa: full − blank | 100 | 77.0 | 3.3 | 73.7 [65.5, 81.4] | 81/1 | 0.000 | 0.000 |
| t W2 countbench: full − blank | 100 | 91.0 | 0.0 | 91.0 [85.0, 96.0] | 91/0 | 0.000 | 0.000 |
| t R2 chartqa: full − blank | 100 | 86.0 | 11.0 | 75.0 [66.0, 83.0] | 75/0 | 0.000 | 0.000 |
| i W1 refcoco: full − blank | 100 | 87.0 | 7.0 | 80.0 [71.0, 88.0] | 81/1 | 0.000 | 0.000 |
| i R1 textvqa: full − blank | 100 | 84.4 | 5.9 | 78.5 [70.8, 85.6] | 84/0 | 0.000 | 0.000 |
| i W2 countbench: full − blank | 100 | 81.0 | 1.0 | 80.0 [72.0, 87.0] | 80/0 | 0.000 | 0.000 |
| i R2 chartqa: full − blank | 100 | 72.0 | 10.0 | 62.0 [53.0, 71.0] | 62/0 | 0.000 | 0.000 |

Kept (Thinking): W1 refcoco yes, R1 textvqa yes, W2 countbench yes, R2 chartqa yes.

| condition | n | score | tokens mean / median | hit cap | thinking closed | answer parsed | visible visual share | s per item |
|---|---|---|---|---|---|---|---|---|
| t-refcoco-full | 100 | 88.0 | 232 / 164 | 0.0 % | 100.0 % | 100.0 % | 1.000 | 9 |
| t-refcoco-blank | 100 | 0.0 | 266 / 134 | 1.0 % | 99.0 % | 10.0 % | 1.000 | 14 |
| t-textvqa-full | 100 | 77.0 | 199 / 78 | 1.0 % | 99.0 % | 99.0 % | 1.000 | 12 |
| t-textvqa-blank | 100 | 3.3 | 511 / 283 | 2.0 % | 98.0 % | 98.0 % | 1.000 | 22 |
| t-countbench-full | 100 | 91.0 | 374 / 98 | 2.0 % | 98.0 % | 98.0 % | 1.000 | 17 |
| t-countbench-blank | 100 | 0.0 | 67 / 60 | 0.0 % | 100.0 % | 100.0 % | 1.000 | 3 |
| t-chartqa-full | 100 | 86.0 | 340 / 141 | 0.0 % | 100.0 % | 100.0 % | 1.000 | 14 |
| t-chartqa-blank | 100 | 11.0 | 694 / 479 | 2.0 % | 98.0 % | 98.0 % | 1.000 | 21 |
| i-refcoco-full | 100 | 87.0 | 43 / 42 | 0.0 % | n/a | 100.0 % | 1.000 | 2 |
| i-refcoco-blank | 100 | 7.0 | 42 / 42 | 0.0 % | n/a | 99.0 % | 1.000 | 2 |
| i-textvqa-full | 100 | 84.4 | 4 / 3 | 0.0 % | n/a | 100.0 % | 1.000 | 0 |
| i-textvqa-blank | 100 | 5.9 | 3 / 2 | 0.0 % | n/a | 100.0 % | 1.000 | 0 |
| i-countbench-full | 100 | 81.0 | 2 / 2 | 0.0 % | n/a | 100.0 % | 1.000 | 0 |
| i-countbench-blank | 100 | 1.0 | 2 / 2 | 0.0 % | n/a | 100.0 % | 1.000 | 0 |
| i-chartqa-full | 100 | 72.0 | 4 / 3 | 0.0 % | n/a | 100.0 % | 1.000 | 0 |
| i-chartqa-blank | 100 | 10.0 | 19 / 3 | 3.0 % | n/a | 100.0 % | 1.000 | 1 |

Estimated wall time of the later gates (100 items, 4 conditions at a time, from Full's seconds per item; pruned conditions can run longer or shorter): G18 0.3 h, G19 0.5 h, G20 0.7 h, G21 0.4 h.

**G17 PASSES**: W1 and R1 kept.

**Scorer version 1 (as stored): verdict W1 and R1 kept; version 2: W1 and R1 kept.** Same decision either way.

## Filtered readout: the items where the image changes the answer

Added 2026-12-22 at the human's request; reported, not the gate's decision. An item is kept for a model and dataset when it is right with the full image and wrong with the gray one in that model's Full and No-image runs (`runs/E016-where-what-floor`), where right means a score ≥ 0.5. The runs cover every item, so the rule can change without a rerun.

| model | cell | dataset | items | right with Full | right with No image | kept | Full read from |
|---|---|---|---|---|---|---|---|
| t | W1 | refcoco | 100 | 88 | 0 | 88 | the run the items were chosen on (biased toward a loss) |
| t | R1 | textvqa | 100 | 80 | 3 | 77 | the run the items were chosen on (biased toward a loss) |
| t | W2 | countbench | 100 | 91 | 0 | 91 | the run the items were chosen on (biased toward a loss) |
| t | R2 | chartqa | 100 | 86 | 11 | 75 | the run the items were chosen on (biased toward a loss) |
| i | W1 | refcoco | 100 | 87 | 7 | 81 | the run the items were chosen on (biased toward a loss) |
| i | R1 | textvqa | 100 | 86 | 6 | 80 | the run the items were chosen on (biased toward a loss) |
| i | W2 | countbench | 100 | 81 | 1 | 80 | the run the items were chosen on (biased toward a loss) |
| i | R2 | chartqa | 100 | 72 | 10 | 62 | the run the items were chosen on (biased toward a loss) |

Kept for both models (the items a Thinking − Instruct comparison uses): refcoco 75, textvqa 70, countbench 78, chartqa 56.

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
| `E016-where-what-floor/t-textvqa-full` | 100 | 100 | 0 | 0 |

Runs used:
- i-chartqa-blank: runs/E016-where-what-floor/i-chartqa-blank
- i-chartqa-full: runs/E016-where-what-floor/i-chartqa-full
- i-countbench-blank: runs/E016-where-what-floor/i-countbench-blank
- i-countbench-full: runs/E016-where-what-floor/i-countbench-full
- i-refcoco-blank: runs/E016-where-what-floor/i-refcoco-blank
- i-refcoco-full: runs/E016-where-what-floor/i-refcoco-full
- i-textvqa-blank: runs/E016-where-what-floor/i-textvqa-blank
- i-textvqa-full: runs/E016-where-what-floor/i-textvqa-full
- t-chartqa-blank: runs/E016-where-what-floor/t-chartqa-blank
- t-chartqa-full: runs/E016-where-what-floor/t-chartqa-full
- t-countbench-blank: runs/E016-where-what-floor/t-countbench-blank
- t-countbench-full: runs/E016-where-what-floor/t-countbench-full
- t-refcoco-blank: runs/E016-where-what-floor/t-refcoco-blank
- t-refcoco-full: runs/E016-where-what-floor/t-refcoco-full
- t-textvqa-blank: runs/E016-where-what-floor/t-textvqa-blank
- t-textvqa-full: runs/E016-where-what-floor/t-textvqa-full
