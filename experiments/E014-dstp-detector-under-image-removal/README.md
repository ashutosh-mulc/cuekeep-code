# E014: DSTP's detector under image removal

- **Created:** 2026-12-15 · **Status:** ☐ pre-registered; thresholds approved 2026-12-17; ready for the server · **Gate:** G15 · **Resolves:** Q23 (its step-level part)
- **Provenance:** [provenance.yaml](provenance.yaml)
- **Tiers:** gate only ([config.gate.yaml](config.gate.yaml)). Run: `./ck run E014` on the machine that holds
  E013's condition folders with their `.gz` files. The analysis runs at the end (`./ck analyze E014` redoes it).

## Pre-registration (written 2026-12-15, before any run; do not edit afterwards)

**Background.**
- **DSTP** (Kim et al., arXiv 2604.12358) prunes visual tokens like FastV, then re-admits some during decoding
  when its detection score falls below τ. The score (RVIS) is the cosine between a decode step's attention over
  the visual tokens and the prefill anchor's. Its premise: the score falls when the reasoning needs visual
  evidence it no longer has.
- **What we know about it.**
  - G11 (E010): the trigger fired in 94–100 % of traces, a median of 15 times per 1,000 tokens on Vision
    Dominant. Its per-item rate tracks where FastV hurts (AUROC 0.65–0.77), but not DSTP's own errors.
  - G12 (E011): on chart pairs, DSTP's edge over FastV is its extra budget.
  - Q23 asks for a test at the level of single steps.
- **What E013 logged.** At every decode step of every trace, at layers 1, 18 and 35:
  - the unpruned RVIS score (`rvis_cos`);
  - the attention mass on the image, from unmasked logits (`key_mass`);
  - and the next-token entropy.

  In its masked conditions the whole image is hidden from a known step t on. That is a known removal of
  evidence at a known step: a direct test of whether the score registers it.
- **Within-trace comparisons only (Q26).** E013's conditions split from one another about 190 tokens in, before
  any mask fires. So a masked trace is compared with itself before t. The null is the unmasked rerun's own change
  at the same step t.
- **What has been seen before this was written.** E013's answers and full texts (G14). Not its step logs: they
  are on the server and have not been analysed. The thresholds below are set without step-log data. They are first
  proposals; the human reviews them before the run.

**Question.** When the image is hidden from step t on, does DSTP's detection score react within the trace, beyond
the change an unmasked trace shows at the same step?

**Hypothesis.** None stated; the rule separates the readings.
- If the score tracks the image's presence, it falls after the image is hidden: **reacts**.
- If it follows the text alone, it changes as it does in the unmasked trace: **no_reaction**.

### Design

- **No generation.** E014 reads E013's runs where they are, on the CPU, in minutes. It sends back small
  summaries; the step logs stay on the server.
- **Units.** Each of the 83 Vision Dominant problems at each mask fraction f ∈ {0.25, 0.5, 0.75}: up to 249
  units.
  - **t** = floor(f × T_ref), E013's mask step (`mask_from_step`). Step t is the first step whose query cannot
    see the image; its query predicts generated token t.
  - **Masked trace:** E013's `img-f25`, `img-f50` or `img-f75` trace of that problem.
  - **Unmasked trace:** E013's `full` trace of the same problem. Nothing is hidden in it.
  - **A unit is used** if both windows fit in both traces and their step logs: t ≥ W, and both are at least
    t + W steps long. A mask that never fired (the trace ended before t) is not used. f = 0 has no window before
    t, so it is only in the reported selectivity table.
- **Windows.** W = 128 steps: before = [t − W, t), after = [t, t + W).
- **Signals.** `rvis_cos/1`, `/18`, `/35`; `key_mass/1`, `/18`, `/35`; `entropy`.
- **Response of a trace** = direction × (mean over after − mean over before).
  - The direction is −1 for RVIS, because DSTP fires when the score falls.
  - It is +1 for the attention mass on the image and for entropy. This is set now: if the model needs the
    missing image, both should rise.
- **Primary signal: `rvis_cos/1`.** This is DSTP's score as G11 ran it: layer K − 1 = 1 (FastV's ranking layer),
  with heads averaged after the softmax.
  - **The one difference from DSTP at run time:** the logged score is over all visual tokens. DSTP's own score
    is over FastV's retained third (Eq. 4–5). E013's masked traces are not pruned, so there is no retained set.
  - The other six signals are reported, not deciding.

### Metric

- **AUROC:** P(masked response > unmasked response), over all pairs of used units (Mann–Whitney; ties count
  half). At 0.5, the score's change at t tells a masked trace from an unmasked one no better than chance.
- **Paired difference:** the mean over units of (masked response − unmasked response).
- **CIs:** percentiles of 2,000 resamples of problems (all of a problem's units together), seed 0.

### Decision rule (computed by `./ck analyze E014` into `gate/*`, on `rvis_cos/1`)

| Outcome | `gate/verdict` | Action |
|---|---|---|
| AUROC ≥ 0.70, and the paired difference's CI is above 0 | `reacts` | The score registers that the image is gone. Next: does it react to evidence the trace *needs* (human; see Unlocks) |
| AUROC ≤ 0.30, and the CI is below 0 | `reacts_opposite` | The score rises when the image is gone, so DSTP would re-admit less when evidence is lost. A result (human) |
| \|AUROC − 0.5\| < 0.10 | `no_reaction` | The score does not register the loss. G11's high trigger rate then reflects something else. A result (human) |
| Anything else | `weak` | Report it (human) |
| Fewer than 60 usable units | `incomplete` | Check the logs |

- **`gate/pass` is true only for `reacts`.** Any other verdict is a result for the paper's second question (is
  DSTP's detection robust?). It is not a reason to rerun with another window, layer or threshold.
- **Sample size (noted before data).** Up to 249 units on 83 problems. Simulated with 240 units on 83 problems
  and this bootstrap, an AUROC near 0.5 has a 95 % CI of about ±0.05 when units are independent, and ±0.03 to
  ±0.04 when units of one problem move together. The no-reaction band (±0.10) and the 0.70 bar are outside that.

### Reported, not deciding

- **The other six signals:** the same AUROC and paired difference, each with its reading under the same rule.
- **DSTP's trigger, simulated** on each trace's primary score with G11's settings (τ = 0.75, L = 20), on the
  schedule of `masking.DSTP`:
  - hits: the share of masked traces with a trigger in [t, t + W);
  - false alarms: the same share in unmasked traces;
  - the difference, with its CI.
- **Subsets:** by mask fraction; and the units whose windows both lie before `</think>` in both traces
  (thinking only).
- **Profile:** the primary score's mean in 32-step bins from t − 256 to t + 256, masked vs unmasked.
- **Selectivity,** over whole traces, for all seven of E013's conditions:
  - the simulated trigger rate per 1,000 steps;
  - the share of steps below τ.

  And per problem: does the unmasked trace's trigger rate separate the problems whose answer `img-f0` changes
  from the rest (AUROC)?
- **Data checks:** units not used, by reason; traces whose step log is not as long as the trace (a flag); the
  SHA-256 of every file read (`run_config.json`).

### What this gate does not test

- **DSTP vs FastV at the same budget on MathVerse** (roadmap C1). At n = 83, with 13 % rerun noise, a
  difference of about 5 points cannot be resolved. G12 already showed that budget explains DSTP's edge on chart
  pairs. It is not run.
- **Whether the score reacts to evidence the trace *needs*.** Hiding the whole image is a removal. After a
  quarter of the trace, it changes answers no more than a rerun does (G14). A reaction here shows that the score
  registers the image's absence, not need. Need is roadmap D (per-step causal reliance).
- **DSTP's run-time score over the retained tokens** (see Design).
- **Q17 stays open.** It asks for a comparison with the earlier harness's code. Reporting layers 1, 18 and 35
  covers the question of which layer.

### Unlocks

- **`reacts`:** (human) a test of need: key-region vs random-region masks at the step level, or roadmap D's
  probe. Then a DSTP-detector main tier, for example on Vision Only and the test split.
- **`no_reaction`, `reacts_opposite` or `weak`:** DSTP's detection becomes a negative or qualified result for
  the paper's second question. The human decides whether DSTP work continues.

### Cost (estimate)

- **CPU only,** where E013's runs are. On a synthetic E013 of full size (83 problems, 7 conditions, traces of
  800–8,000 steps, 6 MB of step logs per condition): 6 s and 0.5 GB of memory.
- **Report:** about 4,000 lines, so one paste.
- **Needs** E013's condition folders with `meta.json`, `results.jsonl`, `steps.jsonl.gz` and `tokens.jsonl.gz`.
  The workstation's copy lacks `config.yaml` and `run_config.json`; E014 does not need them. Without the model's
  tokenizer, only the thinking-only subset is skipped.

### Checks before the run (laptop, 2026-12-15)

- **Dry run** (`./ck dryrun E014`, tiny model): E010 → E013 → E014 end to end.
  - Before t, each masked trace's windows and profile bins equal the unmasked ones. They first differ at t. So
    step t in the logs is the first masked step.
  - Every step log has one entry per generated token.
- **Tests** (`tests/test_step_signals.py`):
  - the simulated trigger reproduces `masking.DSTP`'s triggers from its own scores (20 random seeds);
  - the AUROC matches its O(n²) definition;
  - the bootstrap resamples whole problems;
  - the rule at every boundary.
- **Full-size synthetic run:** a planted drop of 0.03 in the primary score after t is found (AUROC 1.0), and
  signals with nothing planted read `no_reaction`.

## Threshold review (2026-12-17, before any run)

The human delegated the threshold review to Claude ("Just get it done"). The thresholds above are kept
unchanged.
- **The AUROC bands are wide enough.** With about 249 units on 83 problems, the simulated CI is ±0.03–0.05,
  inside the 0.70 / 0.30 bands and the 0.10 no-reaction band.
- **The primary signal stays DSTP's own** (layer 1, heads averaged after the softmax), because the gate asks
  about DSTP's trigger as it ran in G11.

E015 (G16) asks the complementary question with teacher forcing: whether DSTP's windows, and their timing, matter
for the predictions.

## Runs

| Run dir | Tier | Date | Overrides | Notes |
|---|---|---|---|---|
| `runs/E014-dstp-detector-under-image-removal/` | gate | 2026-12-21 | none | commit `2a042e0`, clean; CPU, 13 s; curated copy in `results/` |

## Results

216 usable units on 83 problems (33 units not used: the mask never fired 17, masked trace too short 7, unmasked
too short 6, mask too early 3). Full table: [results/analysis.md](results/analysis.md).

| signal | AUROC [95% CI] | paired difference (masked − unmasked) | reading |
|---|---|---|---|
| **`rvis_cos/1`** (primary, DSTP's score) | **0.507 [0.485, 0.527]** | +0.0005 [−0.0009, +0.0018] | **no_reaction** |
| `rvis_cos/18`, `/35` | 0.477, 0.515 | — | no_reaction |
| `key_mass/1`, `/18`, `/35` | 0.567, 0.620, 0.493 | — | no_reaction, weak, no_reaction |
| `entropy` | 0.468 [0.425, 0.516] | −0.0107 [−0.0335, +0.0125] | no_reaction |

- **The simulated trigger does not know the image is gone.** It fires in [t, t+128) in 82.4 % of masked traces
  and in 82.4 % of unmasked ones. It also fires on almost every trace whether or not the image is visible
  (95.2 % of full traces, 17.4 per 1,000 steps).
- The same at every mask fraction (AUROC 0.516, 0.495, 0.518) and inside the thinking part (0.513).
- AUROC and paired difference recomputed on the laptop from the unit rows: identical.

## Gate decision

**G15 FAILED** (2026-12-22): verdict `no_reaction` on the primary signal. `gate/pass` needs `reacts`.

## Conclusion

Removing the whole image from the attention at a known step does not move DSTP's detection score, at any of the
three layers, beyond what the unmasked rerun does at the same step. The score follows the text, so G11's and
G12's high trigger rates did not mark evidence need. This is about the score as logged over all visual tokens. DSTP
computes its score over FastV's retained third, which E013 did not prune (see Design). The probe also computes the
score from the step's query over the image keys whether or not the mask lets the model read them, so the score can
react only if hiding the image changes the query. (human): whether DSTP work continues. A negative result for the
paper's detection question.
