# Results so far

_Last updated: 2026-12-15, from the server runs decoded up to that date._

This is the one place to read what has run and what it showed. It aims to answer without re-decoding or
re-analysing anything.
- **Sources.** Every number comes from a run directory under `runs/`, which is gitignored. Curated copies
  are in each experiment's `results/` folder, which is in git.
- **Day-by-day record.** In [notebook/](notebook/).
- **Gate status.** In [experiments/gates.yaml](../experiments/gates.yaml) (`python scripts/gate.py list`).
- **Updating.** When new runs land, add a section here and to the experiment's README, and update the
  overview table.

## Overview

| Exp | Gate | What it tests | Verdict | Status |
|---|---|---|---|---|
| [E000](../experiments/E000-env-smoke/) | G1 | Does the model run on the server? Are traces long, and is image KV a large share of memory? | ✓ **Pass** | Done 2026-11-15 |
| [E003](../experiments/E003-attention-shift/) | G3 | Do the image regions the model attends to change during a trace? | ~ **Need more info**: marginal, and the runs disagree | Not decided; paging dropped ([0009](decisions/0009-drop-paging-focus-attention-and-dstp.md)) |
| [E005](../experiments/E005-paging-overhead-microbench/) | G5 | Is paging's bookkeeping cheap next to a decode step? | ✗ **Fail** (round 0) | Round 1 not run; paging dropped |
| [E010](../experiments/E010-no-image-control/) | G11 | Does MathVerse need the image, or does the model answer from priors? | ✓ **Pass, exactly on the threshold**; truncation flagged | Recorded 2026-12-03 |
| [E011](../experiments/E011-counterfactual-chart-pairs/) | G12 | When accuracy looks fine, does pruning still lose the specific evidence? | ✗ **Fail** (`no_gap`): the full model is at ceiling with ~120-token traces | Recorded 2026-12-08 |
| [E012](../experiments/E012-evidence-mask-timing/) | G13 | When in the trace does the answer depend on the key region? | — | Held: the question moved to G14 (decisions/0011) |
| [E013](../experiments/E013-mathverse-image-cutoff-timing/) | G14 | When does the reasoning need the image? (MathVerse, image hidden from part of the trace) | ✓ **Pass; verdict `spread`, but inside rerun noise** (noise flag raised) | Recorded 2026-12-14 |
| E001, E002, E004, E006 | G2, G6, G4, G7 | Paging fidelity, full-model reference, paging pilot | — | Dropped (0009); never run on real data |
| E007 | G8, G9 | Attention vs causal reliance per decode step | — | Not built; candidate after G14 |

Server runs that only checked code (`pytest`, `tiny-*`, `cuda-dryrun-*`, `pt…` tags) are not listed.

---

## E000: environment and premise census (G1) ✓

- **Used to:** check that Qwen3-VL-4B-Thinking runs on the server with the pinned stack, and that the
  project's premise holds.
- **Hypothesis:**
  - traces are 1k–8k tokens;
  - image tokens are most of the prompt on high-resolution inputs;
  - image KV is a minority of decode-time KV once traces are long.
- **Pass rule:**
  1. image tokens are in row-major order;
  2. the median trace is ≥ 300 tokens on at least one dataset;
  3. on ScreenSpot-Pro, the image share of the prompt is ≥ 0.50;
  4. no trace is truncated.
- **Run:** `runs/E000-env-smoke/20261115-234047-gate` (commit `1053902`, local server changes), on
  20 MME and 20 ScreenSpot-Pro dev samples.

| | MME | ScreenSpot-Pro |
|---|---|---|
| Median trace (new tokens) | 104 | 1,020 |
| Image share of the prompt (median) | 0.92 | 0.996 |
| Image share of all KV at the end of the trace (median) | 0.67 | **0.86** |
| Image KV per request (mean) | 67 MiB | 775 MiB |
| Decode ms/token, median (mean) | 33.3 (41.0) | 30.2 (42.9) |

- **Verdict: pass.** All four criteria hold.
- **Hypothesis vs result:** partly wrong, in the premise's favour. MME traces are short, and image KV is
  most of the KV, not a minority.
- **Caveats:**
  - ScreenSpot-Pro was prompted with the bare instruction (0 of 20 click answers), so its traces are
    explanations.
  - The GPU is shared, so the mean timings are inflated.

## E003: attention shift during decoding (G3) ~

- **Used to:** test whether the image regions a trace attends to change while it decodes. If a set chosen
  once serves the whole trace, re-fetching regions has nothing to add over pruning once. This is also
  **DSTP's premise**.
- **Hypothesis (H2):**
  - Re-picking the top regions at every step ("dynamic") covers clearly more attention mass than a set
    fixed after the first 5 % of steps ("static").
  - A set picked one step late ("lag-1") covers almost as much as dynamic.
- **Pass rule** (at a 10 % region budget, g = 4):
  1. the median dynamic − static gap is ≥ 0.10 on at least one dataset;
  2. on the dense windows, the lag-1 gap is ≤ 0.05.

  A gap under 0.05 on both datasets kills the idea; 0.05–0.10 is marginal, and the human decides.
- **Sample:** the gate dump. That is 8 MathVista and 8 ScreenSpot-Pro dev samples × 6 layers × 64 steps
  spread over the trace, plus dense 256-step windows for 2 + 2 samples. This gives 864 units per run.
- **Runs:** six runs on 2026-11-16, at 01:24, 02:26, 03:33, 04:04, 04:51 and 05:14:
  - commit `1053902`, with local server changes;
  - the same config and the same 16 samples in every run;
  - each run took about 20 s, and they are about an hour apart, which fits the dump being re-captured
    before each run;
  - the dump itself did not come back, so what changed between runs is unknown.

| Run | Gap, MathVista | Gap, ScreenSpot-Pro | Lag-1 gap (dense) | c1 shift ≥ 0.10 | c2 lag-1 ≤ 0.05 | Outcome |
|---|---|---|---|---|---|---|
| 01:24 | 0.057 | 0.047 | 0.045 | ✗ | ✓ | marginal |
| 02:26 | 0.055 | 0.049 | 0.046 | ✗ | ✓ | marginal |
| 03:33 | 0.054 | 0.048 | 0.043 | ✗ | ✓ | marginal |
| 04:04 | 0.079 | **0.105** | 0.080 | ✓ | ✗ | c1 only |
| 04:51 | 0.044 | 0.084 | 0.039 | ✗ | ✓ | marginal |
| 05:14 | 0.051 | 0.079 | 0.037 | ✗ | ✓ | marginal |

- **Verdict: need more info.** No run passes and none triggers the kill rule.
  - Attention does move during decoding, but by about 5–8 points of attention mass at a 10 % budget,
    half the pre-registered bar.
  - The spread between runs (ScreenSpot-Pro 0.047–0.105) is as large as the effect.
- **Status:** G3 is not decided; with paging dropped, the decision is moot.
- **For the new direction:** this is evidence that attention shift during decoding exists but is modest
  for this model. That bears on how much DSTP's re-admission can add.
- **Files:** `experiments/E003-attention-shift/results/summary_<run>.json`.

## E005: paging overhead (G5) ✗

- **Used to:** measure whether paging's per-step bookkeeping is small next to a full-KV decode step, and
  whether fetching one step ahead hides the copy from host to GPU.
- **Hypothesis:** the cost is the Python loop over layers plus a host sync per layer, and it fits the
  budget at a refresh interval of 2–4 steps.
- **Pass rule** (4k image tokens, g = 4, the best refresh interval ≤ 4):
  1. overhead ≤ 15 % of a decode step;
  2. waiting for the copy ≤ 5 %.
- **Run:** `runs/E005-paging-overhead-microbench/20261116-000009-gate`, on an H100.
- **Result:**
  - overhead 25.7 ms per step, 0.60× the 42.9 ms baseline (0.85× the 30.2 ms median);
  - waiting for the copy 0.71 ms (1.7 %).
- **Verdict: fail (round 0).**
  - The lookahead hides the copy, and the cause was as hypothesised: a fixed cost of about 2.6 ms per
    layer per refresh, plus about 4 ms per step to build the attention inputs.
  - Round 1 (batched scoring) was built but never ran on the GPU. The laptop comparison on MPS
    (`20261116-005554-cmp-round1`) is not valid evidence.

## E010: no-image control on MathVerse (G11) ✓, on the threshold

- **Used to:** check whether MathVerse questions need the image for this model, or are answered from
  priors, before MathVerse is used to show that pruning hurts.
- **Hypothesis:** none; this is a control.
- **Setup:**
  - 100 dev problems; greedy decoding; 8,192-token cap.
  - Conditions: `full`; `fastv33` (FastV, keeping 33 % of the image tokens); `dstp` (FastV plus DSTP's
    trigger, τ 0.75, L 20); `blank` (a gray image).
  - Arms: **vd, Vision Dominant** decides (question and choices in the text); **vo, Vision Only** is
    reported only (the question is drawn in the image).
- **Decision rule:** gap = FastV − blank on vd.
  - ≤ 5 points: the model answers from priors.
  - ≥ 15 points: the image matters (pass).
  - Between: inconclusive.
  - Any condition hitting the cap on > 15 % of items is flagged.
- **Runs:**
  - vd: `runs/E010-no-image-control/20261127-131231-vd-*`, commit `5b78308`, clean checkout.
  - vo: `20261127-202754-vo-*`, the same commit with local changes.
  - Analysis: `20261128-012946-analysis`.
  - Wall-clock: 6.5 h for vd and 5.0 h for vo, with 4 jobs.
  - The launches at 21:44, 21:45 and 21:51 were stopped while the model was being fetched and have no
    results; the analysis ignores them.

**Vision Dominant (deciding)**

| Condition | Accuracy [95 % CI] | Δ vs full [95 % CI] | Only full / only cond | McNemar p | Hit cap | Mean / median tokens | Visible image tokens |
|---|---|---|---|---|---|---|---|
| full | 50.0 [40.4, 59.6] | | | | 17 % | 3,780 / 2,997 | 1.000 |
| fastv33 | 35.0 [26.4, 44.7] | −15.0 [−24, −7] | 18 / 3 | 0.0015 | **26 %** | 4,389 / 3,582 | 0.333 |
| dstp | 40.0 [30.9, 49.8] | −10.0 [−18, −2] | 14 / 4 | 0.031 | 19 % | 3,879 / 3,072 | 0.366 |
| blank | 20.0 [13.3, 28.9] | −30.0 [−41, −20] | 34 / 4 | 6e-7 | 14 % | 4,403 / 4,221 | 1.000 |

**Vision Only (reported)**

| Condition | Accuracy [95 % CI] | Δ vs full [95 % CI] | Only full / only cond | McNemar p | Hit cap | Mean / median tokens | Visible image tokens |
|---|---|---|---|---|---|---|---|
| full | 54.0 [44.3, 63.4] | | | | 15 % | 3,643 / 2,874 | 1.000 |
| fastv33 | 42.0 [32.8, 51.8] | −12.0 [−22, −3] | 18 / 6 | 0.023 | 22 % | 3,983 / 2,928 | 0.333 |
| dstp | 49.0 [39.4, 58.7] | −5.0 [−14, 4] | 12 / 7 | 0.36 | 19 % | 3,896 / 2,816 | 0.392 |
| blank | 12.0 [7.0, 19.8] | −42.0 [−52, −32] | 43 / 1 | 5e-12 | 2 % | 1,645 / 1,386 | 1.000 |

- **Verdict: pass; `image_matters`.** FastV − blank = **+15.0 points, 95 % CI [5, 25]**.
  - The gap sits exactly on the threshold, and the CI reaches the inconclusive band (5–15).
  - `gate/flag_truncation` is true: FastV hits the cap on 26 % of problems.
  - Recorded in the ledger on 2026-12-03.
- **Pruning costs accuracy.** FastV costs 15 points (p = 0.0015) and DSTP 10 points (p = 0.03) on vd.
  On vo, FastV costs 12 points, against about 8 in the earlier run outside this repo at a 4,096-token cap.
- **Files:** in `experiments/E010-no-image-control/results/`: `analysis_20261128-012946.md` (the tables),
  `.summary.json` (`gate/*`), and the eight condition runs (`results.jsonl` per item).

### Exploratory follow-ups (not pre-registered; they decide nothing)

From `python experiments/E010-no-image-control/explore.py experiments/E010-no-image-control/results`,
saved as `results/exploratory_2026-12-03.md`.

**1. Most of FastV's loss is traces running out of tokens, not wrong answers.**

| | vd | vo |
|---|---|---|
| Items full gets right and FastV loses | 18 | 18 |
| … of which FastV hit the cap | **12** | **11** |
| Median tokens where neither hit the cap (full / FastV) | 2,147 / 2,140 | 2,234 / 2,117 |
| Accuracy on items where no condition hit the cap: full / FastV / DSTP / blank | 53.6 / 48.2 / 48.2 / 25.0 (n = 56) | 62.9 / 53.2 / 59.7 / 14.5 (n = 62) |

Where both finish, pruning does not lengthen the trace. Instead it pushes more traces past the cap. On the
items where nothing hit the cap, FastV − full shrinks to about −5 points on vd, while FastV − blank grows
to +23. That subset is selected on an outcome, so it is only indicative. It still means the
`image_matters` verdict does not depend on truncation, but the size of the pruning cost does
(open question Q20).

**2. Scoring.** Free-form questions are scored by rule, which gives a lower bound. On vd, full scores
20.9 % on free-form (n = 43) and 71.9 % on multiple choice (n = 57). Most of the measured effects come
from multiple choice: there, FastV costs 22.8 points and blank costs 38.6.

**3. DSTP's detector fires almost constantly.**

| | vd | vo |
|---|---|---|
| Items with no trigger | 6 / 100 | 0 / 100 |
| Triggers per item, median (max) | 52 (300) | 92 (374) |
| Triggers per 1,000 tokens, median | 15.0 | 34.6 |
| Share of steps inside a re-admission window (≈ triggers × 21 / tokens) | ≈ 31 % | ≈ 73 % |
| Detection score per item, minimum (median over items) | 0.650 | 0.641 |
| Mean visible image-token fraction (FastV 0.333) | 0.366 | 0.392 |
| DSTP right where FastV is wrong / the reverse | 9 / 4 | 12 / 5 |

On vo, detection re-fires almost as soon as it is allowed to: at most one trigger per 21 steps is possible.

**4. Does the trigger rate point at the items where pruning hurts?** This is per item, not per step.

| The trigger rate separates… | vd AUROC (p) | vo AUROC (p) |
|---|---|---|
| items where FastV changes correctness vs full | 0.65 (0.04) | 0.72 (0.002) |
| items full gets right and FastV loses | 0.65 (0.05) | 0.77 (0.001) |
| items DSTP itself gets wrong | 0.44 (0.33) | 0.46 (0.50) |

- **Reading.** The detector fires more on items that pruning damages, a weak-to-moderate signal. It does
  not tell whether DSTP's own answer will be wrong.
- **DSTP's gain over FastV.** The +5 points on vd and +7 on vo are not yet separated from its extra
  budget (about 3–6 % more visible image tokens). G12's `fastv-matched` condition tests exactly that.

## E011: counterfactual chart pairs under pruning (G12) ✗

- **Used to:** test the problem statement. When pruned accuracy looks fine, does the pruned model still miss
  an edit that flips the answer?
- **Hypothesis:** single-image accuracy stays close to full while pair accuracy falls, or the model gives the
  same answer to both images of a pair more often (collapse).
- **Setup:** 100 synthetic bar-chart pairs (200 images, 475 visual tokens each); greedy, 8,192-token cap.
  Conditions: `full`, `fastv33`, `dstp`, and `fastv-matched` (FastV at DSTP's measured budget, keep 0.3732).
- **Decision rule:** for each pruned condition, against full: c1 single drop ≤ 5; c2 pair drop ≥ 10;
  c3 collapse rise ≥ 10. No condition with c2 or c3 → `no_gap`: revisit the framing (human).
- **Runs:** `runs/E011-counterfactual-chart-pairs/20261127-194228-{full,fastv33,dstp}`,
  `20261127-201548-fastv-matched`, analysis `20261127-202749-analysis`; commit `5b78308` with local
  changes; 33 min wall-clock. Two unplanned repeats on 2026-12-07 give the same verdict (see the README).

| Condition | Single-image acc % [CI] | Pair acc % [CI] | Collapse % | Hit cap % | Median tokens | Single drop | Pair drop | Collapse rise |
|---|---|---|---|---|---|---|---|---|
| full | 100.0 [98.1, 100.0] | 100.0 [96.3, 100.0] | 0.0 | 0.0 | 119 | | | |
| fastv33 | 98.5 [95.7, 99.5] | 98.0 [93.0, 99.4] | 0.0 | 1.5 | 120 | +1.5 [0.0, 4.0] | +2.0 [0.0, 5.0] | +0.0 |
| dstp | 99.5 [97.2, 99.9] | 99.0 [94.6, 99.8] | 1.0 | 0.0 | 120 | +0.5 [0.0, 1.5] | +1.0 [0.0, 3.0] | +1.0 [0.0, 3.0] |
| fastv-matched | 100.0 [98.1, 100.0] | 100.0 [96.3, 100.0] | 0.0 | 0.0 | 122 | +0.0 | +0.0 | +0.0 |

- **Verdict: fail; `no_gap`.** No pruned condition comes near c2 or c3. Recorded in the ledger on 2026-12-08.
- **Why:** the full model is at ceiling. It answers every image right after about 120 tokens of thinking
  (at most 173). There is no long reasoning for pruning to break.
- **FastV's three errors are all runaway traces** that hit the 8,192 cap, as on MathVerse.
- **DSTP vs budget-matched FastV:** FastV at DSTP's budget is as good (single −0.5 [−1.5, 0.0]), so DSTP's
  edge over FastV 33 % is its extra budget (`gate/dstp_gain_is_budget`).
- **Files:** `experiments/E011-counterfactual-chart-pairs/results/` (the analysis, its `gate/*` summary and
  the four condition runs).

---

## E013: MathVerse image cutoff (G14) ✓, verdict inside the noise

- **Used to:** ask when the reasoning needs the image. On MathVerse Vision Dominant, the whole image is
  hidden from a fraction f of G11's trace length on, with prefill untouched. The answer is compared with
  G11's full answer.
- **Setup:**
  - Problems: the 83 that G11's full run finished. Greedy decoding, 8,192-token cap.
  - Conditions: a full rerun, f ∈ {0, 0.25, 0.5, 0.75}, FastV 33 %, and Vision Only from 0 (85 problems).
  - Amendment 1: capped traces are closed by force. Amendment 2: the run used torch 2.11.0+cu130.
- **Decision rule:**
  - front-loaded if from 0 > 20 % and from 0.5 < 5 %;
  - spread if from 0.5 > 10 %;
  - otherwise intermediate.
  - The full rerun's change rate is the noise floor, flagged above 5 %.
- **Runs:** `runs/E013-mathverse-image-cutoff-timing/<condition>/` on 2026-12-08, commit `4f99348` with local
  changes, 7.9 h on one H100.

| Condition | Changed % [CI] | Accuracy % | Hit cap % | Median tokens |
|---|---|---|---|---|
| full (rerun) | 13.3 [7.6, 22.2] | 56.6 | 4.8 | 2,356 |
| image hidden from 0 | 65.1 [54.3, 74.4] | 28.9 | 20.5 | 3,311 |
| from 0.25 | 15.7 [9.4, 25.0] | 49.4 | 9.6 | 2,281 |
| from 0.5 | 14.5 [8.5, 23.6] | 53.0 | 8.4 | 2,309 |
| from 0.75 | 13.3 [7.6, 22.2] | 55.4 | 8.4 | 2,531 |
| fastv33 | 43.4 [33.2, 54.1] | 37.3 | 13.3 | 2,599 |
| Vision Only, from 0 | 88.2 [79.7, 93.5] | 11.8 | 8.2 | 3,658 |

- **Verdict: `spread`; `gate/pass` true; G14 recorded as passed on 2026-12-14.**
- **The noise flag is raised.** The unmasked rerun changes 13.3 % of G11's answers, so both thresholds are
  inside the noise. Only 2.4 % of the rerun's traces match G11's token for token. (Corrected 2026-12-15: this
  said "most of this noise comes from the torch change"; the next bullet shows otherwise.)
- **Greedy decoding does not reproduce itself on the server** (exploratory, from the texts, 2026-12-15).
  - Conditions that run identical code on identical inputs until their mask step split before it in 77–99 %
    of problems, a median of about 190 tokens in, at near-ties (Q26).
  - So a second rerun on the same build would not reproduce the first one either.
  - The late masks are mostly reruns plus a mask, and their change rates include this divergence.
- **Paired with the rerun** (exploratory, after the data):
  - Hiding the image from 0.25, 0.5 or 0.75 changes as many answers as the rerun does (McNemar p = 0.79, 1,
    1).
  - Hiding it from 0 changes far more (p ≈ 3e-12), and so does FastV (p ≈ 1e-5).
- **Accuracy falls step by step as the mask starts earlier:** 56.6 → 55.4 → 53.0 → 49.4 → 28.9 %. After
  0.25 the losses are within noise at n = 83.
- **Forced close (secondary).** 60 of 61 capped traces gave a parseable answer. The rule on forced answers
  gives `intermediate` (from 0.5: 8.4 %, rerun: 9.6 %).
- **Loop check (Q20).** In G11, 17 of FastV's 26 capped traces are ongoing reasoning, not loops. Loops are
  common when the image is gone from decoding (hidden from 0: 10 of 17 capped traces).
- **Reading:**
  - The image is needed during decoding: hiding it from the first generated token is costly even though
    prefill read it.
  - Whether it is still needed after the first quarter of the trace is below what this design could
    detect. The `spread` verdict is not evidence of late dependence.
- **Files:** `experiments/E013-mathverse-image-cutoff-timing/results/` (analysis, loop list, exploratory
  table, the seven runs and, from 2026-12-15, their full texts).

---

## What the results say about the current questions

1. **Does the thinking trace need the image?** On MathVerse Vision Dominant, yes, though only just by the
   pre-registered rule:
   - a gray image costs 30 points;
   - pruning to a third of the image tokens costs 15;
   - about two thirds of that pruning loss shows up as traces that never finish.

   **When it needs it (G14):** at the start of decoding, clearly. Hiding the image from the first generated
   token changes 65 % of answers, although prefill had read it. From a quarter of the trace on, hiding it
   changes no more answers than rerunning the unmasked model (about 13 %). So late dependence, if any, is
   below what E013 could detect.
2. **Does attention move during decoding?** Somewhat: by about 5–8 points of attention mass at a 10 %
   budget (E003), and the runs are not consistent. That limits how much any re-admission scheme can recover.
3. **Is DSTP's detector robust?** Not yet tested properly.
   - From E010: it fires in nearly every trace, often near its maximum rate; its rate tracks where pruning
     hurts (AUROC 0.65–0.77); it does not predict its own failures.
   - Budget-matched FastV (G12): on chart pairs, DSTP's edge is explained by its extra budget. On
     MathVerse this is still untested.
   - The detection score under a known evidence removal now has data: E013's per-step logs (DSTP score,
     attention mass on the image, entropy, under each mask) are on the server, not yet analysed.
4. **Does pruning hide failures that accuracy misses?** Not on synthetic chart pairs (G12 `no_gap`): the
   task is too easy, with ~120-token traces, so it could not show a gap there.

## Open decisions (human)

- **G14: how to read `spread` with the noise flag raised** (pre-registered as the human's call). The late masks
  do not differ from the unmasked rerun, and the noise (13 %) is above both thresholds. Options:
  - **(a) Read it as front-loaded within this design's resolution,** and go on to the analyses of E013's step
    logs (roadmap C, D), which need no new generation.
    - Because traces split early (Q26), those analyses should compare signals within a trace, before vs
      after its own mask step. Comparing conditions at the same step index would compare different texts.
  - **(b) First measure noise in the same environment.**
    - Run a second full rerun on torch 2.11 (about 3 h).
    - 2026-12-15: decoding does not repeat within an environment (Q26). So this rerun would measure a real
      floor for "changed vs E013's own rerun", but with one rerun at n = 83 its interval is about ±7 points.
  - **(c) Build a null perturbation into a new gate,** for example hiding as many random non-image tokens
    from the same step. "Answer changed" then counts only beyond what any perturbation does (Q25).
    - A short server check first (Q26): whether one job per GPU, or deterministic settings, makes reruns
      reproduce. If so, masked and unmasked runs can share their prefix exactly up to the mask step.

- **G12 `no_gap`: decided 2026-12-08 by the human** ([decisions/0011](decisions/0011-after-g12-timing-on-mathverse.md)).
  - The timing question moves to MathVerse Vision Dominant as G14 (E013), next on the server.
  - Harder chart pairs are dropped.
  - The DSTP-detector and per-step analyses will use E013's logs.

- **Truncation.** G11's flag is raised. Rerunning the capped items with a higher cap would show how much of
  the pruning cost is truncation. Its cost and design are not set yet.
- **DSTP comparability (Q17).** Compare our signal layer and head averaging with the earlier harness
  before interpreting any DSTP result further (G12's verdict does not depend on it).
- **Vision Dominant as the deciding arm (Q18):** confirmed by the human on 2026-12-08.
- **After G14:** design the DSTP-detector analysis and G8/G9 (E007) from E013's logs (the logs are on the
  server; the analyses run there). 2026-12-15: the DSTP-detector analysis is pre-registered as E014 (G15). It
  is ready for the server (CPU, about a minute) once the human has reviewed its thresholds.
- **Step back (2026-12-16) and E015 (2026-12-17).** A review of E000–E014 and a literature pass are in
  [stepback_2026-12-16.md](stepback_2026-12-16.md). Outside work and E013 agree that the image is read early
  and in the middle layers.
  - E015 (G16) is pre-registered: teacher-forced passes over E013's traces on the GPU (about 1 h).
    - It maps when and in which layers hiding the image still moves the answer.
    - It splits DSTP's repair of FastV into trigger timing, budget, and early vs late windows.
  - Its thresholds were approved on 2026-12-17 (review delegated; Amendment 1: A reads the reasoning
    steps, not the answer). It is ready for the server with E014.
