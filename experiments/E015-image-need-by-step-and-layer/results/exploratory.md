## E015 exploratory: where in the trace the need for the image sits (not pre-registered)

83 traces, median length 2356 tokens. Image hidden from step 0 in every
layer, teacher-forced on the unmasked trace; thinking steps only, pooled over traces.

| thinking steps | share of steps | mean KL per step, image hidden (nats) | null pass | share of all KL |
|---|---|---|---|---|
| 0-64 | 2.6 % | 0.387 | 0.0005 | 16.6 % |
| 64-256 | 7.9 % | 0.290 | 0.0005 | 37.3 % |
| 256-1024 | 27.0 % | 0.065 | 0.0004 | 28.3 % |
| 1024-end | 62.4 % | 0.018 | 0.0003 | 17.9 % |

The first 256 steps hold 53.8 % of the KL mass in 10.6 % of the steps.

KL here is how far the next-token prediction moves on a fixed text. It is not accuracy, and a large share early
does not show the late steps are free of the image: G16's A1 (hidden from t only) says they are not.
