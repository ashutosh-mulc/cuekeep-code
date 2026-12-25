# E015 exploratory: the DSTP rerun beside the first run (not pre-registered; decides nothing)

Repair is the share of FastV's KL departure from the full model that a condition removes, over all steps of 83
replayed traces. The four right columns are the same share within one part of the thinking.

## first run (joint softmax, same step)

| condition | repair [95 % CI] | visible share | problems closer to Full than FastV | 0-64 | 64-256 | 256-1024 | 1024-end |
|---|---|---|---|---|---|---|---|
| dstp | 0.019 [0.002, 0.038] | 0.361 | 48 of 83 | 0.001 | 0.022 | 0.035 | 0.034 |
| dstp-random | 0.054 [0.032, 0.078] | 0.359 | 50 of 83 | 0.041 | 0.089 | 0.060 | 0.066 |
| fastv-matched | 0.117 [0.082, 0.157] | 0.361 | 63 of 83 | 0.182 | 0.145 | 0.119 | 0.165 |
| sched256 | 0.795 [0.739, 0.839] | 0.437 | 81 of 83 | 1.000 | 1.000 | 0.520 | 0.502 |

- DSTP is closer to Full than random timing on 27 of 83 problems, and than FastV at DSTP's own budget on 17.
- Triggers per trace: median 25, or 1.38 per 100 steps on average.

## rerun (as in the paper)

| condition | repair [95 % CI] | visible share | problems closer to Full than FastV | 0-64 | 64-256 | 256-1024 | 1024-end |
|---|---|---|---|---|---|---|---|
| dstp | 0.009 [-0.019, 0.032] | 0.378 | 43 of 83 | -0.002 | 0.015 | 0.015 | 0.010 |
| dstp-random | 0.055 [0.019, 0.087] | 0.381 | 47 of 83 | 0.051 | 0.113 | 0.066 | 0.053 |
| fastv-matched | 0.153 [0.112, 0.201] | 0.379 | 72 of 83 | 0.218 | 0.184 | 0.157 | 0.212 |
| sched256 | 0.795 [0.739, 0.839] | 0.437 | 81 of 83 | 1.000 | 1.000 | 0.520 | 0.502 |

- DSTP is closer to Full than random timing on 32 of 83 problems, and than FastV at DSTP's own budget on 12.
- Triggers per trace: median 25, or 1.38 per 100 steps on average.

The passes that the change does not touch (FastV and the three schedules) are identical in the two runs, on every problem and in every stored number.
