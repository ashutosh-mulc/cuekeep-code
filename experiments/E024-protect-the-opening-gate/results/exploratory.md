# E024: audit and exploratory follow-ups (decided after the results, none changes G25)

## Audit

- Same problems in the same order in both conditions: True (100).
- sched256: 69 correct under the current scorer, 1 verdicts differ from the ones stored at run time: mathverse-2474.
- fastv-matched: 55 correct under the current scorer, 0 verdicts differ from the ones stored at run time.
- sched256 rows whose visible share is not 256 whole steps and then the kept share: 0.
- Gained / lost: 20 / 6, exact McNemar p 0.00936.

## Is the gain only more finished traces?

The analysis row marked `finished` is the difference in the share of traces that finish, not accuracy among finished traces.

| | sched256 | fastv-matched |
|---|---|---|
| finished traces | 87 | 82 |
| correct among its own finished traces, % | 79.3 | 67.1 |

On the 75 problems both finish, the schedule solves 58 and FastV 50 (9 gained, 1 lost, McNemar p 0.0215).
Of the net 14 problems, 6 involve a trace that one side did not finish and 8 are different answers from two finished traces.
Restricting to problems both finish selects on an outcome of the condition, so read it as a description.

## Visible budget counted per generated token

- sched256: 0.380 per token, 0.419 as the registered mean over problems.
- fastv-matched: 0.418 per token, 0.418 as the registered mean over problems.

## The opening against E013's full image run

- sched256: 83 problems in common, median shared opening 740 characters.
- fastv-matched: 83 problems in common, median shared opening 99 characters.
