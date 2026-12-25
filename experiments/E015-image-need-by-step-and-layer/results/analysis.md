## G16: when and where the thinking model needs the image; where DSTP's repair comes from (E015)

Teacher-forced passes over E013's unmasked traces: every pass reads the same text, so a masked pass differs from the unmasked one only by its mask. Per decode step, KL(unmasked ‖ masked) of the next-token distribution. Ratios are Σ over problems; CIs resample problems (2,000 times).

### A. The map (83 traces)

Cell (t, layers): the image hidden from decode step t on, in those layers only (the prompt still reads it). **Ratio** = Σ over problems of the mean KL over thinking steps [t, end) in that cell ÷ Σ of the same steps' mean KL with the image hidden from step 0 in every layer. 0: what the image gave those steps is already in the text written before t; 1: they lose as much as if the image had never been there.

Round-off floor: the null pass (nothing hidden, the masked kernel path) on the same steps, as a ratio; flag above 0.02 for t ≤ 1024: not raised. A floor can only raise ratios (make the image look more needed), so it is reported, not blocking. Second unmasked pass: identical. Argmax of the unmasked pass = the trace's token on 0.995 of steps.

| t \ layers | all | low | mid | high | top-half | top-sixth | floor | n |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.000 [1.00, 1.00] | 0.059 [0.04, 0.08] | 0.605 [0.58, 0.63] | 0.169 [0.16, 0.18] | 0.731 [0.70, 0.76] | 0.021 [0.02, 0.02] | 0.0046 | 83 |
| 16 | 0.960 [0.95, 0.97] | 0.053 [0.04, 0.08] | 0.576 [0.55, 0.60] | 0.167 [0.15, 0.18] | 0.713 [0.68, 0.74] | 0.021 [0.02, 0.02] | 0.0045 | 83 |
| 32 | 0.927 [0.90, 0.95] | 0.052 [0.04, 0.08] | 0.545 [0.51, 0.58] | 0.163 [0.15, 0.18] | 0.678 [0.64, 0.71] | 0.021 [0.02, 0.02] | 0.0048 | 83 |
| 64 | 0.891 [0.86, 0.92] | 0.049 [0.03, 0.08] | 0.522 [0.49, 0.56] | 0.160 [0.14, 0.17] | 0.639 [0.60, 0.68] | 0.020 [0.02, 0.02] | 0.0054 | 83 |
| 128 | 0.790 [0.74, 0.83] | 0.033 [0.02, 0.04] | 0.471 [0.43, 0.51] | 0.156 [0.14, 0.17] | 0.553 [0.51, 0.59] | 0.023 [0.02, 0.03] | 0.0067 | 83 |
| 256 | 0.681 [0.58, 0.77] | 0.022 [0.02, 0.03] | 0.402 [0.33, 0.47] | 0.136 [0.11, 0.16] | 0.414 [0.36, 0.47] | 0.027 [0.02, 0.03] | 0.0089 | 83 |
| 512 | 0.590 [0.52, 0.65] | 0.025 [0.02, 0.03] | 0.357 [0.30, 0.41] | 0.139 [0.12, 0.16] | 0.386 [0.34, 0.43] | 0.032 [0.03, 0.04] | 0.0136 | 75 |
| 1024 | 0.520 [0.44, 0.60] | 0.026 [0.02, 0.03] | 0.310 [0.26, 0.36] | 0.139 [0.11, 0.17] | 0.353 [0.30, 0.41] | 0.036 [0.03, 0.04] | 0.0175 | 57 |

- **A1, time:** `late`: the first t whose all-layer ratio is ≤ 0.1 (early: by step 256; gradual: by 1024; late: not by then). The first t at ≤ 0.25: None.
- **A2, layers:** from step 0, the largest top set the image can be hidden from at ≤ 0.1: `top-sixth` (checked in order top-half, high, top-sixth).
- **A3, depth bands** (from step 0): low 0.059, mid 0.606, high 0.169; the band whose loss costs most: `mid`. Band effects need not add up.

Secondary, the answer (79 finished traces): Σ answer KL of the cell ÷ Σ answer KL hiding from step 0 in every layer. Mean answer KL hiding from step 0: 0.0143 nats per answer token.

| t | all | low | mid | high | top-half | top-sixth | n |
|---|---|---|---|---|---|---|---|
| 0 | 1.000 | 0.295 | 0.395 | 0.117 | 0.348 | 0.030 | 79 |
| 16 | 0.949 | 0.262 | 0.384 | 0.118 | 0.344 | 0.030 | 79 |
| 32 | 0.909 | 0.256 | 0.353 | 0.119 | 0.327 | 0.031 | 79 |
| 64 | 0.830 | 0.252 | 0.305 | 0.119 | 0.303 | 0.030 | 79 |
| 128 | 0.692 | 0.246 | 0.227 | 0.116 | 0.271 | 0.031 | 79 |
| 256 | 0.597 | 0.232 | 0.156 | 0.118 | 0.243 | 0.030 | 79 |
| 512 | 0.513 | 0.209 | 0.144 | 0.105 | 0.218 | 0.032 | 71 |
| 1024 | 0.470 | 0.181 | 0.133 | 0.120 | 0.227 | 0.036 | 53 |
| answer | 0.512 | 0.218 | 0.098 | 0.117 | 0.219 | 0.030 | 79 |

### B. Where DSTP's repair comes from (83 traces)

Repair = 1 − Σ KL(condition) / Σ KL(FastV 33 %), over every decode step (1: back to the full model; 0: no better than FastV). dstp-random: DSTP's window count at random steps, averaged over seeds per problem. fastv-matched: FastV at DSTP's own budget on each problem.

| condition | repair, all steps [95% CI] | repair, answer | visible image share | KL by thinking segment: 0-64 / 64-256 / 256-1024 / 1024-end |
|---|---|---|---|---|
| fastv33 | 0.000 [0.00, 0.00] | 0.000 | 0.333 | 0.1106 / 0.1072 / 0.0223 / 0.0080 |
| dstp | 0.009 [-0.02, 0.03] | 0.083 | 0.378 | 0.1108 / 0.1056 / 0.0220 / 0.0079 |
| dstp-early | 0.006 [-0.00, 0.02] | 0.004 | 0.336 | 0.1108 / 0.1056 / 0.0220 / 0.0079 |
| dstp-late | 0.004 [-0.02, 0.02] | 0.086 | 0.376 | 0.1106 / 0.1072 / 0.0222 / 0.0079 |
| dstp-random | 0.055 [0.02, 0.09] | 0.016 | 0.381 | 0.1049 / 0.0951 / 0.0208 / 0.0075 |
| fastv-matched | 0.153 [0.11, 0.20] | 0.116 | 0.379 | 0.0865 / 0.0875 / 0.0188 / 0.0063 |
| sched128 | 0.619 [0.56, 0.68] | 0.433 | 0.385 | 0.0000 / 0.0306 / 0.0131 / 0.0044 |
| sched256 | 0.795 [0.74, 0.84] | 0.590 | 0.437 | 0.0000 / 0.0000 / 0.0107 / 0.0040 |
| sched512 | 0.893 [0.86, 0.92] | 0.637 | 0.537 | 0.0000 / 0.0000 / 0.0036 / 0.0036 |

- **B1, trigger timing:** DSTP − random timing = -0.046 [-0.069, -0.023] → `no_repair` (margin 0.05).
- **B2, budget:** DSTP − FastV at DSTP's budget = -0.144 [-0.200, -0.098] → `no_repair`.
- **B3, early vs late:** DSTP's windows before step 256 keep — of its repair, those after — → `no_repair` (at ≥ 0.8).
- **B4, schedule:** sched256 − DSTP = 0.786 [0.723, 0.834]; matches DSTP (above −0.05): True. Compare the visible image shares: the schedule's budget is not DSTP's.

**gate/pass: False** (needs: ≥ 60 traces, A1 early or gradual, and B4 schedule matching DSTP). Pass unlocks the free-generation test of the schedule against DSTP and FastV (main tier); otherwise the human decides.

Runs used:
- dstp: runs/E015-image-need-by-step-and-layer/dstp
- map: runs/E015-image-need-by-step-and-layer/map
