# E025: audit and exploratory follow-ups (decided after the results, none changes G26 or D1)

## Audit

- Same problems in all six conditions: True (300).
- Shared with the dev problems of E013 and E024: 0.
- E026's 150 problems are among them: 150 of 150.
- full: 179 right at 8192, 0 verdicts differ from run time, 0 rows with an unexpected image share.
- sched256: 168 right at 8192, 0 verdicts differ from run time, 0 rows with an unexpected image share.
- prompt-matched: 154 right at 8192, 0 verdicts differ from run time, 0 rows with an unexpected image share.
- dstp: 154 right at 8192, 0 verdicts differ from run time, 0 rows with an unexpected image share.
- fastv-matched: 147 right at 8192, 0 verdicts differ from run time, 0 rows with an unexpected image share.
- fastv33: 143 right at 8192, 0 verdicts differ from run time, 0 rows with an unexpected image share.
- dstp: 282 of 300 traces triggered, 20.5 triggers per 1,000 tokens.

## Paired differences at 8192 tokens, split by finishing

The analysis rows marked `finished` are differences in the share of traces that finish, not accuracy among finished traces.

| a − b | net problems (only a / only b) | p | finish rate a / b, % | both finish: n, a vs b right | p |
|---|---|---|---|---|---|
| sched256 − fastv-matched | +21 (38 / 17) | 0.00646 | 78.3 / 72.0 | 198: 143 vs 137 | 0.263 |
| sched256 − prompt-matched | +14 (36 / 22) | 0.0869 | 78.3 / 72.0 | 194: 142 vs 139 | 0.629 |
| prompt-matched − fastv-matched | +7 (21 / 14) | 0.311 | 72.0 / 72.0 | 198: 143 vs 140 | 0.629 |
| sched256 − fastv33 | +25 (49 / 24) | 0.00463 | 78.3 / 73.0 | 190: 138 vs 127 | 0.0522 |
| sched256 − dstp | +14 (42 / 28) | 0.12 | 78.3 / 75.7 | 199: 144 vs 138 | 0.362 |
| dstp − fastv33 | +11 (27 / 16) | 0.126 | 75.7 / 73.0 | 195: 133 vs 130 | 0.508 |
| full − sched256 | +11 (24 / 13) | 0.0989 | 78.7 / 78.3 | 216: 162 vs 158 | 0.344 |

## The budget match is an average over problems

Thirds by the full run's trace length, as in the analysis. `visible` is the mean share over the first 8192 steps. Matched and fastv33 differ only in the share, spread evenly.

| third | accuracy: full / schedule / matched / fastv33 | visible: schedule / matched / fastv33 | schedule − matched, net | matched − fastv33, net |
|---|---|---|---|---|
| 1 | 79 / 79 / 66 / 62 | 0.510 / 0.422 / 0.333 | +13 | +4 |
| 2 | 73 / 63 / 52 / 50 | 0.397 / 0.423 / 0.333 | +11 | +2 |
| 3 | 27 / 26 / 29 / 31 | 0.362 / 0.423 / 0.333 | -3 | -2 |

## Problems where the schedule saw no more of the image than matched FastV

The schedule shows more than the matched share only on short traces. These are the problems where its own share was at or below the matched one. The set depends on the schedule's own trace length, so it is a description and not a controlled test.

- sched256 − fastv-matched on 187 problems: 43.9 vs 38.5, 25 / 15, p 0.154.
- sched256 − prompt-matched on 187 problems: 43.9 vs 39.0, 28 / 19, p 0.243.

## Visible budget counted per generated token (at the cap)

- sched256: 0.377 per token, 0.423 as the mean over problems.
- prompt-matched: 0.423 per token, 0.423 as the mean over problems.
- fastv-matched: 0.423 per token, 0.423 as the mean over problems.

## Shared opening with the full run

- sched256: median 704 characters.
- prompt-matched: median 122 characters.
- fastv-matched: median 105 characters.

## Are the unfinished traces loops?

Share of repeated word 8-grams in the last 1,000 words, loop at 50 % or more. For a trace that runs past 8192 tokens the text is cut at about that point.

| condition | unfinished at 8,192 | of those loops | finished later, by 16,384 |
|---|---|---|---|
| full | 64 | 17 | 32 |
| sched256 | 65 | 17 | 25 |
| prompt-matched | 84 | 28 | 38 |
| dstp | 73 | 22 | 35 |
| fastv-matched | 84 | 35 | 28 |
| fastv33 | 81 | 29 | 33 |
