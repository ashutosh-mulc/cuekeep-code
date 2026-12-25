## G27: the main findings on Qwen3-VL-8B-Thinking (E026)

### Each condition at its own cap

| condition | n | accuracy % [95% CI] | Δ vs full (pts) [95% CI] | only full / only cond | McNemar p | hit cap % | </think> % | mean / median tokens | visible visual frac |
|---|---|---|---|---|---|---|---|---|---|
| full | 150 | 63.3 [55.4, 70.6] |  |  |  | 10.7 | 89.3 | 2870 / 1708 | 1.000 |
| fastv33 | 150 | 47.3 [39.5, 55.3] | -16.0 [-24.7, -8.0] | 33 / 9 | 0.000272 | 14.0 | 86.0 | 3042 / 1622 | 0.333 |
| fastv-matched | 150 | 54.7 [46.7, 62.4] | -8.7 [-16.0, -1.3] | 23 / 10 | 0.0351 | 14.0 | 87.3 | 2969 / 1822 | 0.458 |
| sched256 | 150 | 64.0 [56.1, 71.2] | +0.7 [-4.7, 6.0] | 9 / 10 | 1 | 11.3 | 88.7 | 2767 / 1719 | 0.459 |
| img-0 | 150 | 28.7 [22.0, 36.4] | -34.7 [-44.0, -25.3] | 61 / 9 | 1.28e-10 | 16.7 | 84.0 | 3436 / 2306 | 0.000 |

### Accuracy / finished traces (%) by token cap

| condition | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|
| full | 15.3 / 24.0 | 43.3 / 58.7 | 55.3 / 74.7 | 63.3 / 89.3 |
| fastv33 | 14.7 / 24.0 | 32.0 / 53.3 | 43.3 / 71.3 | 47.3 / 86.0 |
| fastv-matched | 18.0 / 25.3 | 36.7 / 55.3 | 46.0 / 73.3 | 54.7 / 86.0 |
| sched256 | 15.3 / 25.3 | 40.7 / 55.3 | 58.0 / 79.3 | 64.0 / 88.7 |
| img-0 | 7.3 / 14.7 | 14.0 / 44.0 | 22.0 / 69.3 | 28.7 / 83.3 |

### Paired differences at 8192 tokens (points)

| comparison | n | difference [95 % CI] | gained / lost | McNemar p |
|---|---|---|---|---|
| full − fastv33 | 150 | +16.0 [8.0, 24.7] | 33 / 9 | 0.000272 |
| full − fastv33, finished | 150 | +3.3 [-3.3, 10.0] | 15 / 10 | 0.424 |
| full − img-0 | 150 | +34.7 [25.3, 44.0] | 61 / 9 | 1.28e-10 |
| full − img-0, finished | 150 | +6.0 [-0.7, 12.7] | 18 / 9 | 0.122 |
| sched256 − fastv-matched | 150 | +9.3 [2.7, 16.0] | 21 / 7 | 0.0125 |
| sched256 − fastv-matched, finished | 150 | +2.7 [-2.0, 7.3] | 9 / 5 | 0.424 |
| full − sched256 | 150 | -0.7 [-6.0, 4.7] | 9 / 10 | 1 |
| full − sched256, finished | 150 | +0.7 [-4.0, 5.3] | 7 / 6 | 1 |

- fastv33: of the 33 problems full solves and it does not, 11 are unfinished at 8192.
- fastv-matched: of the 23 problems full solves and it does not, 9 are unfinished at 8192.
- sched256: of the 9 problems full solves and it does not, 4 are unfinished at 8192.
- img-0: of the 61 problems full solves and it does not, 12 are unfinished at 8192.

Visible budget over the first 8192 steps, schedule − matched: +0.0010.

Rule (pre-registered): replicates if full beats FastV and full beats hiding the image from step 0, each with a 95 % CI above 0 and McNemar p < 0.05. The schedule's gain is reported with its CI and does not decide.
**Verdict: replicates** (gate/pass: True)
MathVerse scorer version 3. Verdicts that differ from the ones given at run time: 0.


Runs used:
- vd/fastv-matched: runs/E026-second-model-8b/fastv-matched
- vd/fastv33: runs/E026-second-model-8b/fastv33
- vd/full: runs/E026-second-model-8b/full
- vd/img-0: runs/E026-second-model-8b/img-0
- vd/sched256: runs/E026-second-model-8b/sched256
