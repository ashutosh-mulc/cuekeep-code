# E026: audit and exploratory follow-ups (decided after the results, none changes G27)

## Audit

- Same problems in all five conditions: True (150).
- Problems shared with E024's dev set: 0.
- full: 95 correct under the current scorer, 0 verdicts differ from run time, 0 rows with an unexpected image share.
- fastv33: 71 correct under the current scorer, 0 verdicts differ from run time, 0 rows with an unexpected image share.
- fastv-matched: 82 correct under the current scorer, 0 verdicts differ from run time, 0 rows with an unexpected image share.
- sched256: 96 correct under the current scorer, 0 verdicts differ from run time, 0 rows with an unexpected image share.
- img-0: 43 correct under the current scorer, 0 verdicts differ from run time, 0 rows with an unexpected image share.

## Paired comparisons, and how much is only finishing

The analysis rows marked `finished` are differences in the share of traces that finish, not accuracy among finished traces. The last two columns use only problems that both sides finish.

| a − b | net problems, all | p | net from an unfinished trace | both finish: n, a vs b correct | p |
|---|---|---|---|---|---|
| full − fastv33 | +24 (33 / 9) | 0.000272 | +7 | 119: 84 vs 67 | 0.00151 |
| full − img-0 | +52 (61 / 9) | 1.28e-10 | +7 | 116: 83 vs 38 | 7.05e-11 |
| full − fastv-matched | +13 (23 / 10) | 0.0351 | +4 | 123: 86 vs 77 | 0.0636 |
| sched256 − fastv-matched | +14 (21 / 7) | 0.0125 | +6 | 124: 87 vs 79 | 0.0768 |
| sched256 − fastv33 | +25 (31 / 6) | 4.13e-05 | +8 | 120: 85 vs 68 | 0.000488 |
| full − sched256 | -1 (9 / 10) | 1 | -2 | 127: 91 vs 90 | 1 |

Restricting to problems both finish selects on an outcome of the condition, so read it as a description.

## Visible budget counted per generated token

- sched256: 0.394 per token, 0.459 as the mean over problems.
- fastv-matched: 0.458 per token, 0.458 as the mean over problems.

## Shared opening with the full run

- sched256: median 716 characters.
- fastv-matched: median 118 characters.
- fastv33: median 86 characters.
