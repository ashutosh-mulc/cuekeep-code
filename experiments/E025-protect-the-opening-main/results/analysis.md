## G26: protect the opening, 300 fresh problems (E025)

### Each condition at its own cap

| condition | n | accuracy % [95% CI] | Δ vs full (pts) [95% CI] | only full / only cond | McNemar p | hit cap % | </think> % | mean / median tokens | visible visual frac |
|---|---|---|---|---|---|---|---|---|---|
| full | 300 | 63.7 [58.1, 68.9] |  |  |  | 10.7 | 89.3 | 5080 / 2820 | 1.000 |
| fastv33 | 300 | 51.7 [46.0, 57.3] | -12.0 [-17.3, -6.3] | 56 / 20 | 4.37e-05 | 16.0 | 84.7 | 6027 / 4033 | 0.333 |
| fastv-matched | 300 | 52.7 [47.0, 58.2] | -11.0 [-16.0, -6.0] | 47 / 14 | 2.72e-05 | 18.7 | 82.0 | 6133 / 3478 | 0.423 |
| prompt-matched | 300 | 56.3 [50.7, 61.8] | -7.3 [-12.3, -2.3] | 42 / 20 | 0.00715 | 15.3 | 84.7 | 5891 / 3371 | 0.423 |
| sched256 | 300 | 60.3 [54.7, 65.7] | -3.3 [-7.0, 0.3] | 22 / 12 | 0.121 | 13.3 | 87.0 | 5270 / 2592 | 0.421 |
| dstp | 300 | 56.3 [50.7, 61.8] | -7.3 [-12.7, -2.0] | 47 / 25 | 0.0128 | 12.7 | 87.7 | 5688 / 3626 | 0.386 |

### Accuracy / finished traces (%) by token cap

| condition | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| full | 10.7 / 12.3 | 31.0 / 40.0 | 46.7 / 60.3 | 59.7 / 78.7 | 63.7 / 89.3 |
| fastv33 | 9.3 / 11.3 | 20.7 / 30.3 | 34.3 / 50.7 | 47.7 / 73.0 | 51.7 / 84.0 |
| fastv-matched | 8.3 / 10.7 | 22.3 / 32.7 | 40.3 / 56.3 | 49.0 / 72.0 | 52.7 / 81.3 |
| prompt-matched | 11.0 / 14.0 | 27.7 / 38.3 | 40.7 / 56.0 | 51.3 / 72.0 | 56.3 / 84.7 |
| sched256 | 12.0 / 13.0 | 29.0 / 38.0 | 46.7 / 61.3 | 56.0 / 78.3 | 60.3 / 86.7 |
| dstp | 8.7 / 11.0 | 21.7 / 32.3 | 36.7 / 52.7 | 51.3 / 75.7 | 56.3 / 87.3 |

### Paired differences at 8192 tokens (points)

| comparison | n | difference [95 % CI] | gained / lost | McNemar p |
|---|---|---|---|---|
| sched256 − fastv-matched | 300 | +7.0 [2.3, 11.7] | 38 / 17 | 0.00646 |
| sched256 − fastv-matched, finished | 300 | +6.3 [1.7, 11.3] | 37 / 18 | 0.0145 |
| sched256 − prompt-matched | 300 | +4.7 [0.0, 9.7] | 36 / 22 | 0.0869 |
| sched256 − prompt-matched, finished | 300 | +6.3 [1.3, 11.3] | 41 / 22 | 0.0226 |
| sched256 − dstp | 300 | +4.7 [-0.7, 10.0] | 42 / 28 | 0.12 |
| sched256 − dstp, finished | 300 | +2.7 [-2.7, 8.0] | 36 / 28 | 0.382 |
| sched256 − fastv33 | 300 | +8.3 [3.0, 13.7] | 49 / 24 | 0.00463 |
| sched256 − fastv33, finished | 300 | +5.3 [-0.3, 11.0] | 45 / 29 | 0.0805 |
| full − sched256 | 300 | +3.7 [-0.3, 7.7] | 24 / 13 | 0.0989 |
| full − sched256, finished | 300 | +0.3 [-3.7, 4.3] | 20 / 19 | 1 |
| full − fastv33 | 300 | +12.0 [6.3, 17.7] | 58 / 22 | 7.01e-05 |
| full − fastv33, finished | 300 | +5.7 [0.0, 11.3] | 47 / 30 | 0.0675 |
| dstp − fastv33 | 300 | +3.7 [-0.7, 8.0] | 27 / 16 | 0.126 |
| dstp − fastv33, finished | 300 | +2.7 [-2.3, 7.7] | 32 / 24 | 0.35 |

- fastv33: of the 58 problems full solves and it does not, 36 are unfinished at 8192.
- fastv-matched: of the 49 problems full solves and it does not, 34 are unfinished at 8192.
- prompt-matched: of the 47 problems full solves and it does not, 32 are unfinished at 8192.
- sched256: of the 24 problems full solves and it does not, 17 are unfinished at 8192.
- dstp: of the 50 problems full solves and it does not, 29 are unfinished at 8192.

Visible budget over the first 8192 steps, schedule − matched: +0.0004.

Second test (opening of the trace, not only the prompt): unresolved.

Rule (pre-registered): primary: schedule − FastV at the schedule's budget has a 95 % CI above 0 and McNemar p < 0.05. Read next, and only if that wins: schedule − FastV at the same budget with an unpruned prompt.
**Verdict: schedule_wins** (gate/pass: True)
MathVerse scorer version 3. Verdicts that differ from the ones given at run time: 0.


Runs used:
- vd/dstp: runs/E025-protect-the-opening-main/dstp
- vd/fastv-matched: runs/E025-protect-the-opening-main/fastv-matched
- vd/fastv33: runs/E025-protect-the-opening-main/fastv33
- vd/full: runs/E025-protect-the-opening-main/full
- vd/prompt-matched: runs/E025-protect-the-opening-main/prompt-matched
- vd/sched256: runs/E025-protect-the-opening-main/sched256
