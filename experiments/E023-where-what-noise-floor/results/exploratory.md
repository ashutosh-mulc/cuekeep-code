# E023 exploratory follow-ups (not pre-registered; decide nothing)

## A. What a rerun reproduces

| condition | same text, of 100 | score changed | up / down | cap hits, first run and rerun |
|---|---|---|---|---|
| i-chartqa-full | 100 | 0 | 0 / 0 | 0, 0 |
| i-countbench-full | 100 | 0 | 0 / 0 | 0, 0 |
| i-refcoco-full | 74 | 0 | 0 / 0 | 0, 0 |
| i-textvqa-full | 99 | 1 | 0 / 1 | 0, 0 |
| t-chartqa-full | 59 | 3 | 0 / 3 | 0, 1 |
| t-countbench-full | 78 | 4 | 0 / 4 | 2, 4 |
| t-refcoco-fastv | 72 | 1 | 1 / 0 | 2, 3 |
| t-refcoco-full | 52 | 2 | 1 / 1 | 0, 1 |
| t-textvqa-fastv | 90 | 1 | 1 / 0 | 3, 2 |
| t-textvqa-full | 70 | 0 | 0 / 0 | 1, 1 |

## B. Noise by length of the first run's trace (Thinking, 6 conditions, 600 items)

| tokens in the first run | items | same text | score changed |
|---|---|---|---|
| 0 to 99 | 217 | 88 % | 0 (0.0 %) |
| 100 to 199 | 214 | 75 % | 0 (0.0 %) |
| 200 to 499 | 104 | 62 % | 2 (1.9 %) |
| 500 or more | 65 | 6 % | 9 (13.8 %) |

## C. Every item whose score changed

| condition | item | first score | rerun score | first tokens | rerun tokens |
|---|---|---|---|---|---|
| i-textvqa-full | textvqa-890 | 1.0 | 0.3 | 6 | 6 |
| t-chartqa-full | chartqa-253 | 1.0 | 0.0 | 383 | 159 |
| t-chartqa-full | chartqa-36 | 1.0 | 0.0 | 204 | 685 |
| t-chartqa-full | chartqa-822 | 1.0 | 0.0 | 1714 | 8192 (cap) |
| t-countbench-full | countbench-198 | 1.0 | 0.0 | 1669 | 8192 (cap) |
| t-countbench-full | countbench-27 | 1.0 | 0.0 | 2164 | 937 |
| t-countbench-full | countbench-335 | 1.0 | 0.0 | 1407 | 8192 (cap) |
| t-countbench-full | countbench-39 | 1.0 | 0.0 | 607 | 8192 (cap) |
| t-refcoco-fastv | refcoco-3573 | 0.0 | 1.0 | 834 | 513 |
| t-refcoco-full | refcoco-1253 | 0.0 | 1.0 | 654 | 290 |
| t-refcoco-full | refcoco-3712 | 1.0 | 0.0 | 636 | 976 |
| t-textvqa-fastv | textvqa-4534 | 0.0 | 0.9 | 8192 | 159 |

## D. H1 read from the reruns (FastV − Full, points)

| task | first runs | reruns |
|---|---|---|
| refcoco | -27.0 [-37.0, -17.0] | -26.0 [-36.0, -17.0] |
| textvqa | +0.5 [-4.1, +5.0] | +1.4 [-2.8, +5.6] |

G19's quantity (counting change minus chart change, needs to be −10 or lower), with Full read from:

- the first run: +3.0 [-11.0, +17.0]
- the rerun: +4.0 [-11.0, +19.0]
