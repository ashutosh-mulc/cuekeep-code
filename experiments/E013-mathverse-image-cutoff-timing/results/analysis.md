_Recomputed on the laptop on 2026-12-14 from the runs' results.jsonl with `analyze_g14`; identical to the server's `summary.json` on all 125 non-loop values. The archive did not include the server's analysis.md._

## G14: when does the reasoning need the image? (MathVerse image cutoff)

Answer changed = the extracted answer differs from G11's full answer on the same problem (numeric within 1%, else the same string); a trace that hits the cap counts as changed.

| condition | arm | mask from | n | changed % [95% CI] | changed, not capped | prefix intact % | changed, prefix intact | accuracy % | hit cap % | mean / median tokens | mask reached % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full | vd | — | 83 | 13.3 [7.6, 22.2] | 8.9 (79) | 2.4 | 0.0 (2) | 56.6 | 4.8 | 2815 / 2356 | — |
| img-f0 | vd | 0 | 83 | 65.1 [54.3, 74.4] | 56.1 (66) | 100.0 | 65.1 (83) | 28.9 | 20.5 | 4275 / 3311 | 100.0 |
| img-f25 | vd | 0.25 | 83 | 15.7 [9.4, 25.0] | 6.7 (75) | 19.3 | 0.0 (16) | 49.4 | 9.6 | 3116 / 2281 | 100.0 |
| img-f50 | vd | 0.5 | 83 | 14.5 [8.5, 23.6] | 6.6 (76) | 8.4 | 0.0 (7) | 53.0 | 8.4 | 3024 / 2309 | 96.4 |
| img-f75 | vd | 0.75 | 83 | 13.3 [7.6, 22.2] | 5.3 (76) | 1.2 | 0.0 (1) | 55.4 | 8.4 | 3057 / 2531 | 83.1 |
| vo-img-f0 | vo | 0 | 85 | 88.2 [79.7, 93.5] | 87.2 (78) | 100.0 | 88.2 (85) | 11.8 | 8.2 | 3817 / 3658 | 100.0 |
| fastv33 | vd | — | 83 | 43.4 [33.2, 54.1] | 34.7 (72) | — | — (0) | 37.3 | 13.3 | 3530 / 2599 | — |

The full rerun changes 13.3 % of G11's answers: that is run-to-run noise. **Flag: above 5 %, so the 5 % threshold is within the noise (human).**

Image hidden from 0: 65.1 % of answers changed; from 0.5: 14.5 %.
Rules (pre-registered): from 0 > 20 % and from 0.5 < 5 % → front-loaded; from 0.5 > 10 % → spread; otherwise intermediate. **Verdict: spread.**
Vision Only, image hidden from 0: 88.2 % changed (n = 85).

### Secondary readout: forced close of capped traces (amendment 2026-12-08; not deciding)

Capped traces were closed with Qwen's thinking-budget phrase and answered (1,024-token budget, the condition still active). Changed (forced) = a finished trace changed, or a forced answer differs.

| condition | finished, same | finished, changed | forced, same | forced, changed | forced parsed % | forced hit budget | forced correct | changed % (forced readout) [95% CI] |
|---|---|---|---|---|---|---|---|---|
| full | 72 | 7 | 3 | 1 | 100.0 | 1 / 4 | 2 / 4 | 9.6 [5.0, 17.9] |
| img-f0 | 29 | 37 | 7 | 10 | 100.0 | 5 / 17 | 6 / 17 | 56.6 [45.9, 66.8] |
| img-f25 | 70 | 5 | 5 | 3 | 100.0 | 2 / 8 | 5 / 8 | 9.6 [5.0, 17.9] |
| img-f50 | 71 | 5 | 5 | 2 | 100.0 | 2 / 7 | 4 / 7 | 8.4 [4.1, 16.4] |
| img-f75 | 72 | 4 | 5 | 2 | 100.0 | 2 / 7 | 4 / 7 | 7.2 [3.4, 14.9] |
| vo-img-f0 | 10 | 68 | 0 | 7 | 100.0 | 0 / 7 | 0 / 7 | 88.2 [79.7, 93.5] |
| fastv33 | 47 | 25 | 3 | 8 | 90.9 | 5 / 11 | 3 / 11 | 39.8 [29.9, 50.5] |

Same rule on the forced readout: from 0 56.6 %, from 0.5 8.4 % → **intermediate** (primary: spread).
Forced answers come from traces that did not choose to stop, so their accuracy is a lower bound; they are compared with full's answer.

### Loop check: capped traces (repeated 8-grams in the last 1,000 tokens; loop if ≥ 50%)

From the server's analysis (token ids stay on the server).

| run | hit cap | loops | median share, capped | median share, finished ≥ window | forced right: ongoing | forced right: loop |
|---|---|---|---|---|---|---|
| E013 vd/fastv33 | 11 | 2 | 0.121 | 0.064 | 2 / 9 | 1 / 2 |
| E013 vd/full | 4 | 1 | 0.113 | 0.059 | 1 / 3 | 1 / 1 |
| E013 vd/img-f0 | 17 | 10 | 0.529 | 0.070 | 3 / 7 | 3 / 10 |
| E013 vd/img-f25 | 8 | 2 | 0.122 | 0.065 | 3 / 6 | 2 / 2 |
| E013 vd/img-f50 | 7 | 2 | 0.176 | 0.056 | 3 / 5 | 1 / 2 |
| E013 vd/img-f75 | 7 | 3 | 0.289 | 0.057 | 3 / 4 | 1 / 3 |
| E013 vo/vo-img-f0 | 7 | 3 | 0.418 | 0.067 | 0 / 4 | 0 / 3 |
| G11 vd/full | 17 | 5 | 0.127 | 0.056 | — | — |
| G11 vd/fastv33 | 26 | 9 | 0.144 | 0.066 | — | — |
| G11 vd/dstp | 19 | 6 | 0.298 | 0.063 | — | — |
| G11 vd/blank | 14 | 5 | 0.446 | 0.060 | — | — |

Each capped trace, with the last 300 characters of its text: `analysis.loops.jsonl`.
