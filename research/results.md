# Results so far

> **MathVerse accuracies from E010 to E015 are too low (found 2026-12-23).** They were scored by version 1 of
> the scorer, which marked many correct free form answers wrong. Rescored from E013's saved outputs: full
> 56.6 to 75.9 %, FastV 37.3 to 48.2 %, image hidden from step 0 28.9 to 30.1 % (83 problems, scorer version 3).
> G14's verdict (`spread`) does not change. E010 can only be rescored on the server (`SERVER_CHECKLIST.md`, step 1;
> not reported back yet). Do not quote any of them before that.

_Last updated: 2026-12-28, from the server runs decoded up to that date._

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
| [E014](../experiments/E014-dstp-detector-under-image-removal/) | G15 | Does DSTP's detection score react when the image is hidden mid-trace? | ✗ **Fail** (`no_reaction`): AUROC 0.507 | Recorded 2026-12-22 |
| [E015](../experiments/E015-image-need-by-step-and-layer/) | G16 | When and in which layers does the thinking model need the image; where does DSTP's repair come from? | ✗ **Fail** (A1 `late`): the text does not carry what the image gave the later steps. DSTP repairs nothing, also when rerun as in the paper | Recorded 2026-12-22; `dstp` rerun recorded 2026-12-24 |
| [E016](../experiments/E016-where-what-floor/) | G17 | Where vs what: does each task need the image, and how long are the traces? | ✓ **Pass**: all four tasks kept (+74 to +91 points over a gray image); traces short (median 78–164 tokens) | Recorded 2026-12-22 |
| [E017](../experiments/E017-where-what-h1-split/) | G18 | Does FastV 25 % keep *what* (TextVQA) but lose *where* (RefCOCO) in the thinking model? | ✓ **Pass (H1 holds)**: −27.0 on RefCOCO, +0.5 on TextVQA; the pre-registered kept-token prediction failed | Recorded 2026-12-22 |
| [E018](../experiments/E018-where-what-h2-reasoning/) | G19 | Does the split survive reasoning (counting, charts)? | ✗ **Fail** (`does_not_survive`): FastV loses 41 and 44 points there | Recorded 2026-12-22 |
| [E019](../experiments/E019-where-what-h3-selection/) | G20 | Is the *where* loss due to which tokens are kept, or to how many? | ✗ **Fail** (`budget`), not firm: no method keeps both tasks. Downsample is best on RefCOCO and worst of the three on TextVQA | Recorded 2026-12-24 |
| [E021](../experiments/E021-early-cutoff-detector-window-sweep/) | G22 | Does DSTP's score react when the image is hidden early, where it matters? | ✗ **Fail** (`flat`): AUROC 0.475 early, 0.498 late | Recorded 2026-12-25 |
| [E023](../experiments/E023-where-what-noise-floor/) | G24 | Are the where/what thresholds above rerun noise? | ✓ **Pass** (`above_noise`), for rerun noise only | Recorded 2026-12-24 |
| [E024](../experiments/E024-protect-the-opening-gate/) | G25 | Does the whole image for the prompt and first 256 steps beat even pruning at the same budget? | ✓ **Pass** (`go`): 69.0 against 55.0, +14.0 [4.0, 24.0], 100 dev problems | Recorded 2026-12-24 |
| [E025](../experiments/E025-protect-the-opening-main/) | G26 | The schedule against FastV at its budget, 300 fresh problems | ✓ **Pass** (`schedule_wins`): 56.0 against 49.0; D1 `not_separated` | Recorded 2026-12-28 |
| [E026](../experiments/E026-second-model-8b/) | G27 | Do FastV's cost and the need for the image during the trace hold on the 8B model? | ✓ **Pass** (`replicates`): full 63.3, FastV 33 % 47.3, image hidden from the trace 28.7 (150 problems) | Recorded 2026-12-25 |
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
- **DSTP numbers in this section are from a wrong re-selection** (one softmax where the paper uses two;
  [decisions/0008](decisions/0008-pruning-faithfulness-gates.md), Correction, 2026-12-22). Rerun pending. FastV,
  full and blank are unaffected.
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
- **DSTP vs budget-matched FastV** (old DSTP re-selection, as above; rerun pending)**:** FastV at DSTP's budget is as good (single −0.5 [−1.5, 0.0]), so DSTP's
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


## E014: DSTP's detector under image removal (G15) ✗

- **Used to:** test whether DSTP's detection score (RVIS, layer 1) notices the image being hidden mid-trace.
  No generation: it reads E013's step logs.
- **Run:** `runs/E014-dstp-detector-under-image-removal/` on 2026-12-21, commit `2a042e0`, clean. 216 units on
  83 problems (one problem at one mask fraction). Curated copy in the experiment's `results/`.

| Signal | AUROC, masked vs unmasked rerun [95 % CI] |
|---|---|
| **RVIS, layer 1 (primary)** | **0.507 [0.485, 0.527]** |
| RVIS, layers 18 / 35 | 0.477 / 0.515 |
| Attention mass on the image, layers 1 / 18 / 35 | 0.567 / 0.620 / 0.493 |
| Entropy | 0.468 |

- **Verdict: `no_reaction`; G15 failed (recorded 2026-12-22).** The simulated trigger fires in the next 128
  steps in 82.4 % of masked and 82.4 % of unmasked traces.
- **Reading:** DSTP's score follows the text, not whether the image is there. It is the score over all visual
  tokens, not DSTP's run-time score over FastV's retained ones (E013 did not prune). The probe computes it from
  the query over the image keys even when the mask hides them, so it can react only through a change of the query.

## E015: when and where the thinking model needs the image (G16) ✗

- **Used to:** map how far the text carries what the image gave (hide the image from step t, in some layers,
  teacher-forced on E013's traces), and to split DSTP's repair of FastV into timing, budget and windows.
- **Runs:** `runs/E015-image-need-by-step-and-layer/{map,dstp}/` on 2026-12-21/22, commit `2a042e0` with local
  changes. 83 traces (median 2,356 tokens). KL of the next-token prediction on a fixed text, not accuracy.

| Image hidden from step | 0 | 16 | 64 | 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|---|---|---|
| Same-steps ratio, all layers | 1.00 | 0.96 | 0.89 | 0.79 | 0.68 | 0.59 | 0.52 |

- **Verdict: A1 `late`; G16 failed (recorded 2026-12-22).** By layer band from step 0: low 0.06, mid 0.61,
  high 0.17; hiding the top six layers costs 0.02.
- **In absolute terms the need is front-loaded (exploratory).** With the image hidden from step 0, the mean KL
  per thinking step is 0.39 nats (steps 0–64), 0.29 (64–256), 0.065 (256–1,024), 0.018 (after). The first 256
  steps hold 54 % of the KL mass in 11 % of the steps.
- **DSTP repair** (share of FastV's KL departure removed), from the rerun of 2026-12-23 with the paper's two softmaxes,
  applied from the next step (commit `5303164`, local changes, 8 min):

| Condition | Repair [95 % CI] | First run (joint softmax) | Visible share |
|---|---|---|---|
| DSTP | **0.009 [−0.020, 0.032]** | 0.019 | 0.378 |
| Same windows at random times | 0.055 [0.018, 0.086] | 0.054 | 0.381 |
| FastV at DSTP's budget | 0.153 [0.112, 0.202] | 0.117 | 0.379 |
| Whole image for 128 / 256 / 512 steps, then FastV | 0.62 / 0.79 / 0.89 | the same | 0.38 / 0.44 / 0.54 |

- **DSTP is below both controls:** −0.046 [−0.069, −0.023] against random timing and −0.144 [−0.200, −0.098] against FastV
  at the same budget (exploratory). G16 stays failed, since A1 does not involve DSTP.
- The schedule also shows the whole image to the prompt, which FastV does not, so prefill and early steps are mixed.
- **Limits.** KL on the full model's own text, not accuracy. One model, one benchmark. The paper does not state the signal
  layer or head averaging (Q17). Free generation is E025.

## E016: where vs what, does each task need the image (G17) ✓

- **Used to:** check that the four "where vs what" tasks need the image at all, and measure their trace
  lengths. Qwen3-VL-4B-Thinking, with Qwen3-VL-4B-Instruct as a control, 100 seeded items per task, Full vs a
  gray image of the same size.
- **Runs:** `runs/E016-where-what-floor/<condition>/` on 2026-12-21, commit `2a042e0` with local changes.
  Curated copies in `experiments/E016-where-what-floor/results/`.

| Task (cell) | Full | No image | Full − no image [CI] | Median tokens, Full |
|---|---|---|---|---|
| RefCOCO (W1) | 88.0 | 0.0 | +88.0 [81.0, 94.0] | 164 |
| TextVQA (R1) | 77.0 | 3.3 | +73.7 [65.5, 81.4] | 78 |
| CountBenchQA (W2) | 91.0 | 0.0 | +91.0 [85.0, 96.0] | 98 |
| ChartQA (R2) | 86.0 | 11.0 | +75.0 [66.0, 83.0] | 141 |

Scorer version 2 (decision 0014). Under version 1, as run on the server, ChartQA is 79.0 and +68.0 [59.0, 77.0].

- **Verdict: all four kept; G17 passed (recorded 2026-12-22).** Instruct's floor is at least 62 points on
  every task (61 under scorer version 1).
- **The traces are short.** The thinking model's median trace is 78 to 164 tokens here, against more than
  2,000 on MathVerse. These tasks test what survives pruning at prefill much more than late reasoning.
- **Audit (2026-12-22, laptop; decides nothing).** All 1,600 items rescore to their stored scores from the raw
  outputs with the committed scorer, so the server's unknown local changes did not reach the scoring. Every
  wrong Full answer was read by hand: the CountBench, TextVQA and RefCOCO misses are real errors.
- **ChartQA's metric also scores format.** Under scorer version 1, 13 of Thinking's 21 Full misses are format only (`56.6%` for 56.6, a
  parenthetical or list gold, `U.S.` losing its final period, an unevaluated `62/29`). A format-lenient reading
  gives 92 instead of 79 (Instruct 73 instead of 71). The 7 year items score without the image, since the 5 %
  tolerance accepts any nearby year. G17 stands under either reading. Version 2 fixes the `%` and
  final-period cases (86), and the lenient reading is still reported beside it (open question Q30).
- **Thinking against Instruct** on Full, paired: TextVQA −7.4 [−13.3, −1.8], CountBench +10.0 [+3.0, +17.0],
  RefCOCO unresolved, ChartQA +14.0 [+5.0, +23.0] with scorer version 2 (+19.0 [+10.0, +27.0] when read leniently).
- **Files:** `experiments/E016-where-what-floor/results/` (`analysis_scorer_v2.md`, the server's
  `analysis.md` with version 1, `audit.md`, `exploratory.md`, `item_filter.md`, the 16 runs and the smoke rerun).

## E017: where vs what, H1 (G18) ✓, mechanism reversed

- **Used to:** test whether FastV at 25 % keeps *what* (TextVQA) but loses *where* (RefCOCO) in the thinking
  model. Random selection at the same budget is the control. Full is E016's run.
- **Runs:** `runs/E017-where-what-h1-split/<condition>/` on 2026-12-21, commit `2a042e0` with local changes.
  Measured visible share 0.249 to 0.250 on every item. Curated copies in
  `experiments/E017-where-what-h1-split/results/`.

| Condition | RefCOCO | Δ vs Full [CI] | TextVQA | Δ vs Full [CI] |
|---|---|---|---|---|
| Full | 88.0 | | 77.0 | |
| FastV 25 % | 61.0 | −27.0 [−37.0, −17.0] | 77.5 | +0.5 [−4.1, 5.0] |
| Random 25 % | 69.0 | −19.0 [−27.0, −11.0] | 56.9 | −20.1 [−29.2, −10.9] |

- **Verdict: H1 holds; G18 passed (recorded 2026-12-22).** Rule: FastV − Full ≤ −15 on W1 and ≥ −3 on R1, on
  point estimates.
- **FastV's ranking helps reading and not location.** Against random selection it is +20.6 [11.7, 29.6] on
  TextVQA (exploratory) and −8.0 [−18.0, 2.0] on RefCOCO.
- **The pre-registered kept-token prediction failed.** It said FastV keeps the box interior and drops the
  border. FastV keeps 0.197 of the interior cells, 0.312 of the border ring and 0.260 outside the box
  (random: 0.25 each).
- **Exploratory (2026-12-22):**
  - On the 88 items Full solves, the share of the gold box FastV kept predicts which items it loses
    (AUROC 0.79 [0.68, 0.89]; random 0.55). This holds within each third of box size.
  - Of FastV's 30 lost items, 14 are near misses (IoU 0.25–0.5) and 6 miss the object entirely.
- **Full audit (2026-12-22, exploratory):**
  - Random costs both tasks about 20 points. The task by selection interaction is −28.6 [−42.3, −15.4]:
    the where/what asymmetry belongs to FastV's selection, not to pruning as such.
  - The RefCOCO loss holds at every IoU threshold (FastV − Full −15 / −27 / −42 at 0.3 / 0.5 / 0.7). Over
    all 100 items FastV and random cannot be told apart on locating.
  - Each selection loses the items where it kept little of the object. On the 17 items only FastV loses,
    FastV kept 0.15 of the box (random 0.25). On the 7 only random loses, FastV kept 0.37 (random 0.22).
  - In 5 FastV traces, all wrong, the model says the named object is not in the image. FastV kept 0.13 to
    0.17 of its box in each. Random: 1 such trace. Full: none.
  - On TextVQA, FastV gives Full's answer on 82 of 100 items, random on 60.
- **Reading:** the outcome split replicates. The grounding loss goes with FastV's ranking missing the
  referred object, not with a dropped border.
- **Not known:** the server's local code changes (not in the archive), though rescoring all 400 items from
  the raw outputs reproduces every stored score. No rerun floor on these tasks, though the loss is one-sided
  (30 lost, 3 gained) and a 3-item smoke rerun per condition reproduced 18 of 18 answers.
- **Files:** `experiments/E017-where-what-h1-split/results/` (analysis, `audit.md`, `exploratory.md`, the
  four runs).

## E018: where vs what, H2 (G19) ✗

- **Used to:** test whether the where/what split extends to tasks with a reasoning step (CountBenchQA, ChartQA),
  Thinking with Instruct as control. FastV and random at 25 %, 100 items per cell, scorer version 2.
- **Runs:** `runs/E018-where-what-h2-reasoning/<condition>/` on 2026-12-21/22, commit `2a042e0` with local
  changes. Curated copies in the experiment's `results/`.

| Cell | Thinking: Full / FastV / Random | Instruct: Full / FastV / Random |
|---|---|---|
| W1 RefCOCO | 88.0 / 61.0 / 69.0 | 87.0 / 56.0 / 71.0 |
| R1 TextVQA | 77.0 / 77.5 / 56.9 | 84.4 / 80.4 / 68.7 |
| W2 CountBench | 91.0 / 50.0 / 37.0 | 81.0 / 57.0 / 34.0 |
| R2 ChartQA | 86.0 / 42.0 / 27.0 | 72.0 / 38.0 / 40.0 |

- **Verdict: `does_not_survive`; G19 failed (recorded 2026-12-22).** Thinking ΔW2 − ΔR2 = +3.0 [−11.0, +17.0]
  (needed ≤ −10). Scorer versions 1 and 2 give the same verdict, as does the item filter.
- **FastV now loses three of four tasks**, TextVQA alone is kept. Reasoning gives no rescue: on counting the
  thinking model loses 17 points more than Instruct.
- **Exploratory:** 28 % of Thinking ChartQA traces under FastV (29 % under random) reach the 8,192 cap, none
  under Full. 27 of the 28 (all 29) are loops by G14's check. Counting errors are undercounts (45 of 50 wrong FastV counts are too low).
- **Files:** `experiments/E018-where-what-h2-reasoning/results/` (analysis, `audit.md`, `exploratory.md`, 12 runs).

## E019: where vs what, H3 (G20) ✗, not firm

- **Used to:** ask whether FastV's RefCOCO loss comes from *which* tokens it keeps (selection) or from *how many* (budget).
  DivPrune picks a spread-out set of tokens. Downsample shrinks the image to a quarter of the tokens. Thinking model, 25 %.
- **Rule:** selection if one method recovers at least half of FastV's RefCOCO loss and stays within 3 points of FastV on
  TextVQA. Otherwise budget.
- **Runs:** `runs/E019-where-what-h3-selection/<condition>/` on 2026-12-23, commits `5303164` and `8255aaf` with local
  changes, 100 items per task.

| 25 % of the tokens | RefCOCO | Recovered | TextVQA | Against FastV [CI] |
|---|---|---|---|---|
| Full, all tokens (E016) | 88.0 | | 77.0 | |
| FastV (E017) | 61.0 | 0 | 77.5 | |
| Random (E017) | 69.0 | 0.30 | 56.9 | −20.6 [−29.6, −11.7] |
| DivPrune | 73.0 | 0.44 | 74.7 | −2.8 [−9.2, 3.5] |
| Downsample | 80.0 | 0.70 | 68.9 | −8.6 [−16.3, −1.2] |

- **Verdict: `budget`; G20 failed (recorded 2026-12-24).** DivPrune misses the first part, Downsample the second.
- **Not firm.** DivPrune missed by 2 items. One of the two methods meets both rules in 24 % of item resamples (exploratory).
- **The label misleads.** At one budget RefCOCO runs from 61 to 80, so the choice of tokens matters: Downsample − FastV is
  +19.0 [9.0, 29.0], Holm p 0.005. Downsample is still 8 points [2, 14] below Full, so the budget matters too.
- **Exploratory:**
  - FastV and Downsample fail in opposite places. The task by method contrast is +27.6 [15.3, 40.4].
  - DivPrune is not resolved from random on RefCOCO (+4.0 [−6.0, 15.0]). It is on TextVQA (+17.8 [8.3, 27.3]).
  - With IoU ≥ 0.7: Full 83, Downsample 68, DivPrune 47, random 45, FastV 41.
  - Downsample's TextVQA losses are mostly misread letters and digits.
- **Not separated:** even coverage, a smaller input to the image encoder, and an intact position grid all differ between
  Downsample and the masked methods. E027 tests the positions.
- **Files:** `experiments/E019-where-what-h3-selection/results/` (analysis, `audit.md`, `exploratory.md`, 6 runs).

## E021: early image cutoffs and DSTP's detector (G22) ✗

- **Used to:** check whether DSTP's score reacts when the image is hidden early, where hiding it changes many answers. G15
  tested only late cutoffs. 83 MathVerse problems, Thinking 4B.
- **Runs:** `runs/E021-early-cutoff-detector-window-sweep/<condition>/` on 2026-12-23, commits `8255aaf` and `4f4a50f` with
  local changes.
- **Verdict: `flat`; G22 failed (2026-12-25).** AUROC 0.475 early and 0.498 late, difference −0.022 [−0.066, 0.023]. Early
  cutoffs change 33.1 points more answers. No window from 8 to 128 steps helps.
- **Exploratory, accuracy when the whole image is hidden from a point on** (scorer version 3, with E013's runs):

| hidden from | 0 % | 2 % | 5 % | 10 % | 15 % | 25 % | 50 % | 75 % | never |
|---|---|---|---|---|---|---|---|---|---|
| median step | 0 | 44 | 111 | 223 | 334 | 558 | 1116 | 1674 | |
| accuracy % | 30.1 | 34.9 | 43.4 | 57.8 | 66.3 | 68.7 | 69.9 | 74.7 | 75.9 |

- **Exploratory, against E024:** on 70 problems with a cutoff near step 256, the schedule scores 75.7 and removal 64.3,
  +11.4 [2.9, 21.4]. So the third of the image kept after the opening seems to matter. Not registered, dev problems.
- **Files:** `experiments/E021-early-cutoff-detector-window-sweep/results/` (analysis, `exploratory.md`, 4 runs, the sweep).

## E023: where vs what, rerun noise (G24) ✓

- **Used to:** run ten finished conditions a second time and check that each threshold of G17 to G20 is larger than what a
  plain rerun changes.
- **Runs:** `runs/E023-where-what-noise-floor/<condition>/` on 2026-12-23, commit `5303164` with local changes.

| Rerun − first run, points | RefCOCO | TextVQA | CountBench | ChartQA |
|---|---|---|---|---|
| Thinking, Full | 0.0 | 0.0 | −4.0 | −3.0 |
| Thinking, FastV 25 % | +1.0 | +0.9 | | |
| Instruct, Full | 0.0 | −0.7 | 0.0 | 0.0 |

- **Verdict: `above_noise`; G24 passed (recorded 2026-12-24).** All ten thresholds are above their 95 % band. The smallest
  margin is 3 points against 1.2 (TextVQA).
- **What it does not cover:** drawing other items. That moves the same TextVQA differences by about ±5 to 7 points.
- **Exploratory:**
  - The noise is in long traces: 0 of 431 Thinking items under 200 tokens changed score, 9 of 65 at 500 or more did.
  - H1 repeats with both sides rerun: −26.0 [−36.0, −17.0] on RefCOCO, +1.4 [−2.8, 5.6] on TextVQA.
- **Do not apply these bands to MathVerse** (Q33). Its traces run past 2,000 tokens.
- **Files:** `experiments/E023-where-what-noise-floor/results/` (analysis, `audit.md`, `exploratory.md`, 10 runs).

## E024: protect the opening of the trace (G25) ✓

- **Used to:** check in free generation whether the whole image for the prompt and the first 256 steps, and FastV after it,
  beats FastV at the same average visible budget. 100 MathVerse dev problems, Thinking 4B, 8,192-token cap.
- **Runs:** `runs/E024-protect-the-opening-gate/<condition>/` on 2026-12-23, commits `5303164` and `8255aaf` with local changes.

| | schedule | FastV, same budget |
|---|---|---|
| accuracy % | 69.0 | 55.0 |
| traces finished | 87 | 82 |
| visible image share | 0.419 | 0.418 |

- **Verdict: `go`; G25 passed (2026-12-24).** +14.0 points [4.0, 24.0], 20 gained and 6 lost, McNemar p 0.0094.
- **Exploratory:** finishing more traces is not the whole gain. On the 75 problems both finish it is 58 against 50.
- **Not shown yet:** whether the prompt or the first steps do it, and whether it holds on fresh problems (E025).
- **Files:** `experiments/E024-protect-the-opening-gate/results/` (analysis, `exploratory.md`, 2 runs).

## E025: the schedule on 300 fresh problems (G26) ✓

- **Used to:** test the schedule against FastV at the same visible budget on problems no run had used, and to separate the
  unpruned prompt from the first 256 steps. Thinking 4B, MathVerse, read at 8,192 tokens.
- **Runs:** `runs/E025-protect-the-opening-main/<condition>/`, 2026-12-23 to 26, commit `4f4a50f` with local changes.

| | full | schedule | prompt whole, then FastV | DSTP | FastV, schedule's budget | FastV 33 % |
|---|---|---|---|---|---|---|
| accuracy % | 59.7 | 56.0 | 51.3 | 51.3 | 49.0 | 47.7 |
| traces finished % | 78.7 | 78.3 | 72.0 | 75.7 | 72.0 | 73.0 |
| visible image share | 1.000 | 0.421 | 0.423 | 0.386 | 0.423 | 0.333 |

- **Verdict: `schedule_wins`; G26 passed.** Schedule − FastV at its budget is +7.0 [2.3, 11.7], p 0.0065.
- **D1: `not_separated`.** Schedule − prompt-matched is +4.7 [0.0, 9.7], p 0.087, so the prompt and the first steps are not
  told apart.
- **Exploratory:** most of the gain is fewer unfinished traces (on problems both finish, 143 against 137). Loops among
  unfinished traces: schedule 17, matched FastV 35, full 17. The 8B runs (E026) do not show this.
- **Not shown:** that the schedule matches the full image (3.7 points below, interval to 7.7), a DSTP gain, or any speed or
  memory saving.
- **Files:** `experiments/E025-protect-the-opening-main/results/` (analysis, `analysis_with_d1.md`, `exploratory.md`, 6 runs).

## E026: the main findings on the 8B model (G27) ✓

- **Used to:** check that FastV's cost and the need for the image during the trace hold on Qwen3-VL-8B-Thinking. 150
  MathVerse test problems (the first 150 of E025's), 8,192-token cap.
- **Runs:** `runs/E026-second-model-8b/<condition>/` on 2026-12-24 and 25, commit `4f4a50f` with local changes.

| | full | schedule | FastV, schedule's budget | FastV 33 % | image hidden from the trace |
|---|---|---|---|---|---|
| accuracy % | 63.3 | 64.0 | 54.7 | 47.3 | 28.7 |
| traces finished % | 89.3 | 88.7 | 86.0 | 86.0 | 83.3 |
| visible image share | 1.000 | 0.459 | 0.458 | 0.333 | 0.000 |

- **Verdict: `replicates`; G27 passed (2026-12-25).** Full − FastV 33 % is +16.0 [8.0, 24.7]. Full − hidden is +34.7
  [25.3, 44.0].
- **Reported, not deciding:** schedule − FastV at its budget is +9.3 [2.7, 16.0], on problems that did not pick the 256
  steps. Full − schedule is −0.7 [−6.0, 4.7].
- **Not shown yet:** a second model family, and whether the unpruned prompt or the first steps give the gain (E025).
- **Files:** `experiments/E026-second-model-8b/results/` (analysis, `exploratory.md`, 5 runs).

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

   **E015 changes this reading.** On the same traces, the later steps still move when the image is hidden from
   them: about half as much (at step 1,024) as if it had never been there. E013's answers-changed measure was
   too coarse to show it. The need is largest early in absolute terms and persists late in relative terms.
2. **Does attention move during decoding?** Somewhat: by about 5–8 points of attention mass at a 10 %
   budget (E003), and the runs are not consistent. That limits how much any re-admission scheme can recover.
3. **Is DSTP's detector robust?** No, on the removal test (G15): the score does not react when the whole image
   is hidden mid-trace (AUROC 0.507), and its trigger fires as often without the image as with it.
   - Early cutoffs give the same answer (G22): AUROC 0.475, although hiding the image there changes half of the answers.
   - From E010: it fires in nearly every trace, often near its maximum rate; its rate tracks where pruning
     hurts (AUROC 0.65–0.77); it does not predict its own failures.
   - Budget-matched FastV (G12): on chart pairs, DSTP's edge is explained by its extra budget. On
     MathVerse this is still untested.
   - Teacher-forced (E015, rerun with the paper's re-selection): DSTP removes 0.9 % [−2.0, 3.2] of FastV's KL
     departure. Random timing removes 5.5 % and FastV at DSTP's budget 15.3 %. Free generation is E025.
4. **Does pruning hide failures that accuracy misses?** Not on synthetic chart pairs (G12 `no_gap`): the
   task is too easy, with ~120-token traces, so it could not show a gap there.
5. **What does pruning lose, where things are or what they are? (G17, G18)** At a quarter of the tokens,
   FastV keeps reading (TextVQA +0.5) and loses grounding (RefCOCO −27.0), in the thinking model too. It is
   20.6 points better than random selection on reading and no better on grounding. The loss is not the
   predicted dropped border: FastV keeps less of the referred object than random selection does, and it loses
   the items where it kept least of it (exploratory). **The split does not survive reasoning (G19):** counting
   and chart reading lose as much as grounding (−41 and −44), so only TextVQA is kept.

   **Which tokens, or how many? (G20)** Both. Shrinking the image is 19 points better than FastV on RefCOCO at the same
   budget and 8.6 points worse on TextVQA, and it is still 8 points below the full image. No method tested keeps both.
   These differences are larger than rerun noise (G24), but the 3-point TextVQA rule is within item-sampling error.
6. **Does it matter when in the trace the budget is spent? (G25)** On 100 dev problems, yes: the whole image for the prompt
   and first 256 steps, then FastV, scores 69.0 against 55.0 for FastV spread evenly at the same budget. E026 repeats it on the 8B model
   and 150 fresh problems (64.0 against 54.7). On 300 fresh problems (G26) it holds at +7.0 (56.0 against 49.0),
   but the prompt is not told apart from the opening (D1 `not_separated`).

## Open decisions (human)

- **G20 failed as `budget` (2026-12-24): the direction is the human's call.** The registered direction is a coarse view of the
  whole image plus fine detail on demand. E019 supports trying it: the two halves fail on different items. Three
  cautions: the verdict missed by 2 items, plain downsampling is a known strong baseline (arXiv 2510.07143, not read yet), and
  a new experiment needs two model families (decision 0018).

- **G15, G16 and G19 failed (2026-12-22).** Each is pre-registered as the human's call:
  - **Decided 2026-12-22** (delegated, [decisions/0015](decisions/0015-queue-decided-2026-12-22.md)): G20 on W1/R1 only,
    the DSTP reruns go ahead, and the paper is reframed. The items as they stood:
  - G19: run G20 (selection or budget) on W1/R1 only, or not at all.
  - G16: what the paper says about when the image is needed, and whether to re-run E015's DSTP passes with
    the paper's two-softmax re-selection (about 1.8 GPU-hours, the `dstp` condition's earlier wall time).
  - G15: whether DSTP work continues beyond reporting the negative result.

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
  and in the middle layers. (That was the view then. E015 contradicted "early" on 2026-12-22: G16 failed.)
  - E015 (G16) is pre-registered: teacher-forced passes over E013's traces on the GPU (about 1 h).
    - It maps when and in which layers hiding the image still moves the answer.
    - It splits DSTP's repair of FastV into trigger timing, budget, and early vs late windows.
  - Its thresholds were approved on 2026-12-17 (review delegated; Amendment 1: A reads the reasoning
    steps, not the answer). It is ready for the server with E014.
