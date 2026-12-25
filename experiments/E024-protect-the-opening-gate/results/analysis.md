## G25: protect the opening, first check (E024)

### Each condition at its own cap

| condition | n | accuracy % [95% CI] | Δ vs sched256 (pts) [95% CI] | only sched256 / only cond | McNemar p | hit cap % | </think> % | mean / median tokens | visible visual frac |
|---|---|---|---|---|---|---|---|---|---|
| sched256 | 100 | 69.0 [59.4, 77.2] |  |  |  | 13.0 | 87.0 | 3649 / 2835 | 0.419 |
| fastv-matched | 100 | 55.0 [45.2, 64.4] | -14.0 [-24.0, -4.0] | 20 / 6 | 0.00936 | 18.0 | 83.0 | 3974 / 2926 | 0.418 |

### Accuracy / finished traces (%) by token cap

| condition | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|
| sched256 | 11.0 / 13.0 | 26.0 / 32.0 | 50.0 / 62.0 | 69.0 / 87.0 |
| fastv-matched | 11.0 / 14.0 | 23.0 / 32.0 | 41.0 / 59.0 | 55.0 / 82.0 |

### Paired differences at 8192 tokens (points)

| comparison | n | difference [95 % CI] | gained / lost | McNemar p |
|---|---|---|---|---|
| sched256 − fastv-matched | 100 | +14.0 [4.0, 24.0] | 20 / 6 | 0.00936 |
| sched256 − fastv-matched, finished | 100 | +5.0 [-3.0, 14.0] | 12 / 7 | 0.359 |

Visible budget over the first 8192 steps, schedule − matched: +0.0008.

Rule (pre-registered): pass if schedule − FastV at the schedule's budget is at least 3 points, with matched budgets.
**Verdict: go** (gate/pass: True)
MathVerse scorer version 3. Verdicts that differ from the ones given at run time: 1.


Runs used:
- vd/fastv-matched: runs/E024-protect-the-opening-gate/fastv-matched
- vd/sched256: runs/E024-protect-the-opening-gate/sched256
