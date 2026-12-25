# E015: Image need by step and layer, and where DSTP's repair comes from

- **Created:** 2026-12-17 · **Status:** ✗ G16 failed (A1 `late`), 2026-12-22; `dstp` rerun 2026-12-23, verdict unchanged. Pre-registered, amended once and approved 2026-12-17, before any run · **Gate:** G16
- **Provenance:** [provenance.yaml](provenance.yaml) · **Background:** [research/stepback_2026-12-16.md](../../research/stepback_2026-12-16.md)
- **Tiers:** gate only ([config.gate.yaml](config.gate.yaml)). Run: `./ck smoke E015`, then `./ck run E015`, where E013 ran.
  The main tier (free generation, below) is held by G16 and not built.

## Pre-registration (written 2026-12-17, before any run; do not edit afterwards)

**Question.** Two parts, on the same traces:
- **A. When and where does the thinking model need the image?**
  - Given its own reasoning text so far, does hiding the image from decode step t on still move the model's
    predictions for its final answer?
  - In which layers (all, thirds, the top half, the top sixth)?
- **B. Where does DSTP's repair of FastV come from?** Possible sources:
  - its trigger's timing;
  - its larger image budget;
  - early windows vs late ones.

  And does a plain schedule match it: the whole image for the first N steps, FastV's third after.

**Why.** The step back (2026-12-16) left two findings and one puzzle:
- Our E013 and four outside papers agree that the image is read early in the trace and in the middle layers.
  - E013 found this only at the answer level, inside a 13 % rerun noise floor (Q25, Q26).
  - Sammani & Deligiannis 2026 measured time and depth separately, on models with a reasoning prompt, not
    thinking variants.
- DSTP's trigger looked busy and unselective in G11 and G12.
- The puzzle: if late reasoning barely uses the image, how does DSTP gain 20 points over FastV in its own paper?

Teacher forcing removes the noise floor: every pass reads the same text, so a difference is the mask's alone.

**Hypotheses** (stated before data; the decision rules below do not depend on them):
- A: the image is needed **early** (most of its effect on the answer is gone by step 256) and in the **middle**
  layers. Only the top few layers can give it up from step 0.
- B: DSTP's repair comes mostly from its **early** windows. Its trigger timing is no better than random timing
  with the same number of windows. A schedule with the whole image for 256 steps matches it.

### Design

- **Traces.** E013's unmasked rerun (`runs/E013-mathverse-image-cutoff-timing/full`): the 83 MathVerse Vision
  Dominant problems.
  - The token ids are in `tokens.jsonl.gz` on the job host. The problems and prompts come from G11's run
    through E013's `run_config.json`.
  - Answer readouts use the 79 traces that finished (did not hit the cap) and close `</think>`. Part B uses
    all 83.
  - Each trace is replayed as one teacher-forced pass over prompt + trace. Row P−1+s is decode step s, as in
    `masking.py`.
- **Model and precision:** Qwen3-VL-4B-Thinking, bf16, SDPA, one GPU, as in E013. No sampling.
- **Measure.** At every decode step: KL(p_unmasked ‖ p_masked) of the next-token distribution, and the
  change in log-probability of the trace's own token (`analysis/teacher_forced.py`). Per pass these are
  summarised by `eval/tf_measures.py`:
  - over all steps;
  - over the steps from t on;
  - over the thinking segments 0–64, 64–256, 256–1,024 and 1,024–end;
  - over the answer: the tokens after `</think>`.
- **Condition `map` (A).** For each trace:
  - **Grid cells:** the image (every visual token) is hidden from decode step t on, in one layer set.
    - t ∈ {0, 16, 32, 64, 128, 256, 512, 1,024}, plus "answer" (from the first token after `</think>`).
    - Layer sets of the 36: all; low 0–11; mid 12–23; high 24–35; top half 18–35; top sixth 30–35.
    - Cells with t ≥ T are skipped.
    - The prompt still reads the image during prefill, as in E013.
  - **Controls:**
    - a second unmasked pass (determinism);
    - a null pass that hides nothing but runs the masked kernel path (the round-off floor).
- **Condition `dstp` (B).** For each trace:
  - FastV, keep 1/3, ranked at layer 1, masked from layer 2 on.
  - DSTP (FastV plus trigger, τ 0.75, L 20, signal at layer 1, heads averaged after the softmax: G11's
    settings), replayed on the trace.
    - Its signal layer is below FastV's first masked layer, so the schedule of a fixed trace does not depend
      on the masking.
    - Tested equal to decode-time DSTP: same triggers, re-admitted tokens and predictions.
  - DSTP with only its windows that start before step 256 (`dstp-early`), and with only those from step 256
    on (`dstp-late`). The two add up to DSTP.
  - DSTP's window count at random steps, 5 seeds (`dstp-random`). The same spacing rule applies, and each
    window re-admits the top-k of its own step's attention, so only the timing is random.
  - FastV at DSTP's own budget on that problem (`fastv-matched`).
  - `schedN`: the whole image for the prompt and steps < N, FastV's third from step N on, for N ∈ {128, 256,
    512}.
- **Stored:**
  - `results.jsonl`: one row per problem with every pass's summary (comes back with `./ck report`);
  - `profiles.jsonl.gz`: per-step KL in 32-step bins for figures (stays on the server);
  - `run_config.json`: the SHA-256 of the source files (Q24).

### Decision rules (computed by `./ck analyze E015` into `gate/*`)

Answer ratio of a cell = Σ over problems of the cell's mean answer KL ÷ Σ of the same with the image hidden from
step 0 in all layers. It uses the problems whose thinking reaches t. CIs resample problems (2,000 times, seed 0).

| Key | Rule |
|---|---|
| `gate/flag_floor` | the null pass's answer ratio > 0.02: the map sits on round-off; reported, and blocks the pass |
| **A1** `gate/time_verdict` | the first grid t with all-layer ratio ≤ 0.10: `early` if t ≤ 256, `gradual` if t ≤ 1,024, else `late`. Fewer than 60 answered problems: `incomplete` |
| **A2** `gate/layers_givable_from_0` | from step 0, the largest of top half, high (top third) and top sixth with ratio ≤ 0.10, or none |
| **A3** `gate/reading_band` | of low, mid and high, the band whose loss from step 0 costs most (reported) |
| repair | 1 − Σ KL(condition) ÷ Σ KL(FastV), over every decode step |
| **B1** `gate/timing_verdict` | repair(DSTP) − repair(random timing), as below: `informative` / `no_better_than_random` / `worse_than_random` / `unclear` |
| **B2** `gate/budget_verdict` | repair(DSTP) − repair(FastV at DSTP's budget): `beats_budget` / `budget` / `below_budget` / `unclear` |
| **B3** `gate/early_late_verdict` | `early` if dstp-early keeps ≥ 80 % of DSTP's repair, `late` if dstp-late does, else `both` |
| **B4** `gate/schedule_matches` | repair(sched256) − repair(DSTP) > −0.05 |

- **B1 and B2 classes:**
  - first class: Δ ≥ 0.05 with the CI above 0;
  - second: |Δ| < 0.05;
  - third: Δ ≤ −0.05 with the CI below 0;
  - otherwise `unclear`.
- **When B1–B3 are not read:** if DSTP's own repair is below 0.05, they read `no_repair`. Fewer than 60 traces:
  `incomplete`.
- **`gate/pass`:** 60 or more answered problems, floor not flagged, A1 `early` or `gradual`, and B4 true.

**On pass.** Unlocks the main tier: free generation on the 100 MathVerse Vision Dominant dev problems at the
8,192 cap, schedN vs DSTP vs FastV vs full. Accuracy and trace length show whether the schedule keeps DSTP's
accuracy. N is the A1 step, or 256. It is not built yet; it is pre-registered separately after G16.

**On fail.** The human decides:
- A1 `late`: the image keeps mattering through the trace, the opposite of the outside reports. That is a
  result about thinking models, and it changes the direction.
- B4 false: DSTP's late windows or its trigger matter. B1 and B3 say which, and E014's reaction test becomes
  more important.

**Noise and sample size (noted before data).**
- Teacher-forced KL has no rerun noise. What varies is the problem sample: 79 answered problems, with CIs from
  resampling problems.
- The null pass measures the round-off floor. The ratio threshold (0.10) is five times the floor flag (0.02).
- The repair margins (0.05) are first proposals. Their CIs, from 83 problems, will show whether 0.05 is above
  the sampling noise; if it is not, the verdicts read `unclear` rather than deciding wrongly.

**Does not test.**
- Accuracy under free generation: that is the main tier.
- Hiding the image from the prompt's text tokens: the prompt always reads it, as in E013.
- Whether the text that carries the image's information can be located. This is the step back's option (c),
  e.g. the meta-tokens analysis.
- Other models, or Vision Only.
- Hiding at t is decode-only and in fixed layer sets. Hiding single regions, or by attention rank, is not
  tested.

### Cost (estimate; `./ck smoke E015` measures it on 2 problems first)

- **Passes per trace:** `map` about 57 (fewer on short traces); `dstp` 13, plus one unmasked reference
  pass each.
- **Time per pass:** about 0.3–1 s for a pass over ~4,000 tokens (prompt plus a median 2,356-token trace)
  on the 4B model on an H100. That gives:
  - `map`: about 30–80 min;
  - `dstp`: about 10–20 min;
  - they run side by side (`jobs: 2`).
- **Memory:** logits are never held for the whole trace (hidden states through the LM head, in chunks), so
  memory is the model plus one pass.
- **If the smoke's time per problem × 83 exceeds 6 GPU-hours,** stop and ask (human).

### Checks before the run

- [x] Teacher-forced passes reproduce masked generation step for step on the tiny model, for every policy used
  (`tests/test_teacher_forced_tiny_model.py`):
  - unmasked and null;
  - the image from step 0 or from step 7;
  - in some layers only;
  - FastV and schedN;
  - DSTP replayed, with the same triggers.
- [x] Rows before a mask step are bit-exact (zero KL) on the CPU; KL and log-prob changes match a direct
  computation.
- [x] `./ck dryrun E015` (E010 → E013 → E015 on the tiny model) and its report: results and analysis come
  back, the `.gz` profiles do not.
- [x] Thresholds reviewed and approved (Amendment 1).
- [ ] `./ck smoke E015` on the server: time per problem, prompt length, argmax agreement (should be near 1;
  greedy traces from another process can differ at near-ties).

## Amendment 1 (2026-12-17, before any run): threshold review

**Who.** The human delegated the review of the thresholds to Claude ("Just get it done"), and so approved the
outcome. No E015 data existed. Nothing from E013 beyond what is cited above was looked at.

**Change: A's deciding measure is the reasoning, not the answer.**
- **Why.** Under teacher forcing the trace is fixed. Its last thinking steps state the conclusion ("…so the answer
  is C"), and the answer restates it. Hiding the image would then barely move the answer, at any t, including
  from step 0. The original answer ratio would divide one small number by another, and could make the image
  look unneeded when it is.
- **The new measure: the same-steps ratio.** For a cell (t, layers):
  - **numerator:** the mean KL over thinking steps [t, end of thinking) with the image hidden from t in those
    layers;
  - **denominator:** the mean KL over the *same* steps with the image hidden from step 0 in every layer;
  - each summed over problems.
- **Reading.** Near 0: the text written before t carries what the image gave those steps. Near 1: they lose as
  much as if the image had never been there. This is the "has the image's information moved into the text?"
  question.
- **What uses it:**
  - every trace, the capped ones included, since thinking runs to T;
  - the A1, A2 and A3 rules above, with the same thresholds;
  - `min_problems` (60), which now counts traces.
- The answer ratio is still computed and reported as a secondary readout.
- `run.py` stores, for the passes that hide from step 0 and for the null pass, the mean KL from each grid step to
  the end of thinking (`kl_from`). These give the denominators and the floor on the same steps.

**Change: the round-off floor is per step and does not block the pass.**
- It is now computed on the same steps, for each t, and flagged above 0.02 for t ≤ 1,024.
- Round-off adds KL to the numerator, so it can only raise ratios. That makes the image look more needed, never
  less. So it cannot produce `early` or `gradual`, and it no longer blocks the pass.

**Added (reported, not deciding):** the first t whose all-layer ratio is ≤ 0.25 (`gate/first_t_at_loose_ratio`).
This shows the shape of the decay when 0.10 is never reached.

**Kept, after review:**
- **0.10, by step 256 / by step 1,024.**
  - 0.10 is strict: the text must carry 90 % of what the image gave the later steps.
  - Step 256 is about a tenth of the median trace (2,356 tokens), and about where E013's earliest late mask
    (from 0.25, median step 558) had already lost its effect. The outside reports put the peak within the first
    few tens of tokens.
  - Step 1,024 is under half the median trace.
- **The repair margin 0.05, with CIs from resampling problems.** A difference inside the sampling noise reads
  `unclear`, so the margin cannot decide on noise. DSTP's own ablation shows differences of 1–15 points between
  trigger variants (FastV 32.2, random trigger 37.7, DSTP 52.5), so 5 % of FastV's departure is a small,
  detectable share.
- **min_repair 0.05, early_share 0.80, the schedule at N = 256:** as above.
- **Pass:** ≥ 60 traces, A1 `early` or `gradual`, and B4.

**Code and tests:** `gate_analysis.analyze_g16` and `tests/test_tf_measures.py`. The tiny-model test checks that the
same-steps denominators are stored and that the null pass sits on round-off.

E014's thresholds (G15) were approved unchanged in the same review.

## Runs

| Run dir | Tier | Date | Overrides | Notes |
|---|---|---|---|---|
| `runs/E015-image-need-by-step-and-layer/` (`map`, `dstp`) | gate | 2026-12-21/22 | none | commit `2a042e0` with local changes; 83 traces; curated copy in `results/` (`map`, `dstp_joint_softmax`). The `dstp` passes use the **joint-softmax** re-selection (no `reselect` setting then; see the note below) |
| `runs/E015-image-need-by-step-and-layer/dstp` | gate | 2026-12-23 | `--only dstp --fresh dstp` | commit `5303164` with local changes; 83 traces; `reselect: per_set`, `apply_from: next`; 8 min; curated copy in `results/dstp` |

## Results

Full tables: [results/analysis.md](results/analysis.md). Its part B is the DSTP rerun of 2026-12-23. The tables of the
first DSTP run are in [results/analysis_joint_softmax.md](results/analysis_joint_softmax.md). Controls: the second unmasked pass is identical, the
round-off floor is below 0.02 at every t, argmax agreement 0.995.

**A. When the image is needed** (same-steps reasoning-KL ratio: image hidden from step t ÷ hidden from step 0,
on the steps from t; 0 = the text before t already holds what the image gave):

| t | 0 | 16 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|
| ratio (all layers) | 1.000 | 0.960 | 0.891 | 0.790 | 0.681 | 0.590 | 0.520 |

Never ≤ 0.10, never ≤ 0.25. **`late`.** By layer band, hidden from step 0: low (0–11) 0.059, **mid (12–23)
0.606**, high (24–35) 0.169, top half 0.731, **top sixth (30–35) 0.021**. So the top six layers can give up the
image from the start, and the mid layers carry most of the need. The answer-token ratios are lower (0.60 at
t = 256) on very small KL (0.014 nats per answer token when hidden from 0).

**B. DSTP's repair** (share of FastV's KL departure removed; joint-softmax re-selection):

| condition | dstp | dstp-random | fastv-matched | sched128 | sched256 | sched512 |
|---|---|---|---|---|---|---|
| repair | 0.019 | 0.054 | 0.117 | 0.619 | 0.795 | 0.893 |
| visible image share | 0.361 | 0.359 | 0.361 | 0.385 | 0.437 | 0.537 |

DSTP's own repair is below 0.05, so B1–B3 read `no_repair`. In the paired differences, random timing and
budget-matched FastV both remove more (DSTP minus each: −0.035 [−0.055, −0.018] and −0.098 [−0.139, −0.063]). B4: an
image-for-256-steps schedule removes 0.776 [0.712, 0.823] more than DSTP, at a larger budget. Read the schedule
rows with two things in mind: the schedule also shows the whole image to the **prompt**, which FastV does not, so
prefill and early decode steps cannot be separated here, and its KL is zero by construction for the first N steps
(later steps still improve: 0.022 → 0.011 nats at 256–1,024 for N = 256).

**Exploratory (decided after the data; [exploratory.py](exploratory.py), [results/exploratory.md](results/exploratory.md)).**
The ratio is relative. In absolute terms the need is concentrated early: with the image hidden from step 0, the mean
KL per thinking step is 0.387 nats in steps 0–64, 0.290 in 64–256, 0.065 in 256–1,024 and 0.018 after (the null
pass: about 0.0004). **The first 256 steps hold 53.8 % of the KL mass in 10.6 % of the thinking steps.** So the
dependence is front-loaded, and what remains late is not carried by the text.

The think-step ratios (all, mid, high, top sixth at t = 0, 64, 256, 512, 1024) were recomputed independently from
`results.jsonl` and match the analysis.

## Gate decision

**G16 FAILED** (2026-12-22): A1 `late` (needs `early` or `gradual`). B4 is true. **(human)** decides.

## Conclusion

The reading "the image is read early and late look-back is not real use" does not hold in the teacher-forced
measure. Late steps lose about half as much when the image is hidden from then on as when it was never there. The
size of that loss is small in nats and falls steeply with step. Both statements are true and the paper must say
both. DSTP results need the paper-literal re-selection (`reselect: per_set`, now the code's default) before any
claim about DSTP's repair; the current rows are the repo's earlier joint-softmax variant. (Rerun on 2026-12-23 with the
paper's re-selection: see "Result of the DSTP rerun" below. DSTP still repairs nothing.)

### Config note (2026-12-22, code review)
`profile_passes: [null, ...]` parses as YAML `None`, not the pass named "null", so the null pass's per-step profile
was not stored. The config is left as run. The null pass's summary values are unaffected. Any later config must
write `"null"`.

### Rerun of the DSTP passes (2026-12-22)
The code and config now use the paper's re-selection (`reselect: per_set`). Rerun `dstp` only, where E013 ran:
`./ck run E015 --only dstp --fresh dstp --gpus 0` (1.8 h the first time). The old folder is kept as
`dstp.old-<time>`; `map` is not rerun. After a stop, resume **without** `--fresh`. The gate verdict cannot
change: G16 fails on A1, which comes from `map`. B1–B4 may change.

### Result of the DSTP rerun (ran 2026-12-23, recorded 2026-12-24)

DSTP now re-selects with the paper's two softmaxes and applies the set from the next step. **It still repairs nothing.**

| Condition | repair, first run | repair, rerun [95 % CI] | visible share, rerun | problems closer to Full than FastV, rerun |
|---|---|---|---|---|
| dstp | 0.019 | **0.009 [−0.020, 0.032]** | 0.378 | 43 of 83 |
| dstp-random (same windows, random steps) | 0.054 | 0.055 [0.018, 0.086] | 0.381 | 47 of 83 |
| fastv-matched (FastV at DSTP's budget) | 0.117 | 0.153 [0.112, 0.202] | 0.379 | 72 of 83 |
| sched256 (unchanged) | 0.795 | 0.795 [0.738, 0.837] | 0.437 | 81 of 83 |

- **B1 to B3 still read `no_repair`, B4 is still true, and G16 stays failed** (A1 comes from `map`, which was not rerun).
- **Paired differences:** DSTP − random timing −0.046 [−0.069, −0.023]. DSTP − FastV at the same budget −0.144 [−0.200, −0.098].
- **Checks.** The FastV and schedule passes are identical to the first run in every stored number, on all 83 problems, so only
  the DSTP change moved. DSTP triggered equally often on every problem in both runs. The committed analysis gives the server's values.
- **Reading.** On these traces the 4.5 % of the image that DSTP adds is worth nothing at the moments and places DSTP picks. The same share
  given to FastV from the start removes 15 % of its departure. This closes the "not paper-literal" caveat for the
  re-selection and its timing.
- **Limits.** This is next-token KL on the full model's own text, not accuracy, on one model and one benchmark. The paper does not state the
  signal layer or how heads are combined, so those two are still our choice (Q17). It does not show that DSTP fails in free generation. E025
  measures that.
- Side by side: [results/exploratory_dstp.md](results/exploratory_dstp.md), from [exploratory_dstp.py](exploratory_dstp.py).
- **Do not run `./ck analyze E015` while `dstp.g16-original-20261222` is inside the run folder.** The analysis takes that backup for the
  `dstp` condition and reports the old numbers.
