# E010: No-image control on MathVerse

- **Created:** 2026-11-26 · **Status:** ☐ ready to run · **Gate:** G11 (the plan's gate 1; G1–G3 were already taken in the ledger)
- **Decision record:** [research/decisions/0008](../../research/decisions/0008-pruning-faithfulness-gates.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tiers:** gate only ([config.gate.yaml](config.gate.yaml)). Analysis: `python scripts/analyze_gates.py experiments/E010-no-image-control/config.gate.yaml`.

## Pre-registration (written 2026-11-26, before any run; do not edit afterwards)

**Question.** Does MathVerse require the image for Qwen3-VL-4B-Thinking, or are many of its questions
answered from priors? An earlier MathVerse run (outside this repo, at a 4,096-token cap) found FastV at
33 % keep costing only about 8 points, with 41–42 % of traces hitting the cap in every condition. Tan et al.
(arXiv 2604.12035, v4) report that LLaVA-1.5-7B answers 58.9 % of ScienceQA-IMG without the image vs 63.8 %
with it. Before MathVerse is used to show that pruning hurts, we need to know how much of it needs the image.

**Hypothesis.** None. This is a control; the decision rule below maps each outcome to an action.

### Design

- **Model and decoding.** Qwen/Qwen3-VL-4B-Thinking, bf16, SDPA, greedy decoding, `max_new_tokens` 8,192 (the
  plan's new default), seed 0, the processor's default image settings. A trace that does not close
  `</think>` before the cap has no answer.
- **Problems.** MathVerse testmini. The 788 problem indices go through the repo's dev split (DEV_SEED
  20261112, dev size 150); the first 100 dev problems are used. The earlier run's "100 vision-only
  questions, seed 0" are not in this repo. If that list is supplied (`dataset.ids_file`), it is used
  instead, and the notebook records this before the run.
- **Arms** (the same 100 problems in each):
  - **vd, Vision Dominant (deciding arm).** The question and the answer choices are in the text, and the
    essential conditions are only in the diagram.
  - **vo, Vision Only (reported, not deciding).** This is the version of the earlier run. In it the question
    text is empty and the question *and its choices* are drawn in the image (checked on the dataset
    2026-11-26). A blank image therefore removes the question itself, so this arm's blank condition cannot
    measure priors. It is still run, for continuity at the 8,192 cap. It shows whether the FastV and DSTP
    gaps widen once fewer traces are truncated.
- **Conditions** (each arm; `cuekeep.conditions`):
  - `full`: the unmodified model.
  - `fastv33`: FastV, keep 0.333 of the visual tokens, ranked at layer 1 by the last prompt token's
    attention, masked from layer 2 on (official FastV ranking rule; KV masking, not deletion).
  - `dstp`: `fastv33` plus DSTP's trigger and re-admission, with τ 0.75 and L 20. The signal is read at
    layer 1, with heads averaged after the softmax; these are choices the paper leaves open (decisions/0008).
  - `blank`: the image replaced by uniform gray (128, 128, 128) of the same size, which gives the same
    visual-token count and prompt layout. `blank-mean` (the image's mean colour) is defined but not run.
- **Prompt and scoring.** The dataset's `query_cot` prompt. Answers are scored by rule
  (`score_mathverse`): the option letter for multiple choice, and numeric or normalised-string equality
  for free-form answers. The official protocol uses a GPT judge, so free-form accuracy here is a lower
  bound. All conditions share the scorer.

### Decision rule (computed by `analyze_gates.py` into `gate/*`)

Let gap = accuracy(fastv33) − accuracy(blank) on arm **vd**, in points, paired over the same items.

| Outcome | `gate/verdict` | Action |
|---|---|---|
| gap ≤ 5 (blank ≥ FastV − 5) | `priors` | MathVerse mostly measures priors for this model: stop using it as the main testbed; go to G12 with counterfactual pairs |
| gap ≥ 15 | `image_matters` (`gate/pass` true) | MathVerse stays usable; G12 still runs |
| 5 < gap < 15 | `inconclusive` | Report it; G12 runs anyway; (human) decides MathVerse's role |

- **Also recorded.** For every condition: the truncation rate at 8,192 (`hit_cap`), the `</think>` rate,
  and the mean and median output length. If any condition hits the cap on more than 15 % of items,
  `gate/flag_truncation` is true: flag it before further gates.
- **Also reported, not deciding:** the vo arm; paired accuracy differences with bootstrap CIs;
  discordant counts and exact McNemar p; and the mean visible visual-token fraction (DSTP's budget).
- **Unlocks.** Further MathVerse experiments; none is planned yet. G12 does not depend on G11.
- **Noise (noted before data).** With n = 100, one accuracy has SE ≈ 5 points. The 5-point boundary is
  therefore about one SE from the paired difference, so a verdict near it is noise-limited. The verdict
  is printed with the bootstrap CI.

### Cost (estimate; recompute from the first runs)

At 8,192 tokens, MathVerse traces are long: in the earlier run, 41–42 % hit the 4,096-token cap. Assume
about 4,500 tokens per item and about 50 ms per token per job with 4 jobs sharing the H100 (E000 measured
41–43 ms with one job). One condition then takes about 6 h, and one arm about 6 h wall-clock with
`--jobs 4`, so two arms take about 12 h. The plan's 2 GPU-hours assumed much shorter traces.

## Runs

| Run dir | Arm | Condition | Date | Notes |
|---|---|---|---|---|
| `runs/E010-no-image-control/20261127-131231-vd-full` | vd | full | 2026-11-27 | Commit `5b78308`, clean checkout. 4.9 h |
| `runs/E010-no-image-control/20261127-131231-vd-fastv33` | vd | fastv33 | 2026-11-27 | Same commit, clean. 6.5 h |
| `runs/E010-no-image-control/20261127-131231-vd-dstp` | vd | dstp | 2026-11-27 | Same commit, clean. 6.4 h |
| `runs/E010-no-image-control/20261127-131231-vd-blank` | vd | blank | 2026-11-27 | Same commit, clean. 5.4 h |
| `runs/E010-no-image-control/20261127-202754-vo-{full,fastv33,dstp,blank}` | vo | all four | 2026-11-27 | Commit `5b78308` with local server changes (`git_dirty: true`), not reported. 5.0 h wall-clock with 4 jobs |
| `runs/E010-no-image-control/20261127-{214410,214500,215120}-*` | — | all four | 2026-11-27 | Stopped while fetching the model; no results. Ignored |
| `runs/E010-no-image-control/20261128-012946-analysis` | both | analysis | 2026-11-28 | **The gate analysis.** `analyze_gates.py`; it matches a local rerun |

Shared H100, 4 jobs. Curated copies, with the per-item `results.jsonl` of all eight condition runs, are in
[results/](results/).

## Results

From [results/analysis_20261128-012946.md](results/analysis_20261128-012946.md). Accuracy in %, with
Wilson 95 % CIs; Δ with paired bootstrap CIs; exact McNemar p.

**Arm vd (deciding)**

| Condition | Accuracy | Δ vs full | Only full / only cond | McNemar p | Hit cap | `</think>` | Mean / median tokens | Visible image tokens |
|---|---|---|---|---|---|---|---|---|
| full | 50.0 [40.4, 59.6] | | | | 17 % | 84 % | 3,780 / 2,997 | 1.000 |
| fastv33 | 35.0 [26.4, 44.7] | −15.0 [−24, −7] | 18 / 3 | 0.0015 | 26 % | 77 % | 4,389 / 3,582 | 0.333 |
| dstp | 40.0 [30.9, 49.8] | −10.0 [−18, −2] | 14 / 4 | 0.031 | 19 % | 81 % | 3,879 / 3,072 | 0.366 |
| blank | 20.0 [13.3, 28.9] | −30.0 [−41, −20] | 34 / 4 | 6.0e-7 | 14 % | 88 % | 4,403 / 4,221 | 1.000 |

**Arm vo (reported)**

| Condition | Accuracy | Δ vs full | Only full / only cond | McNemar p | Hit cap | `</think>` | Mean / median tokens | Visible image tokens |
|---|---|---|---|---|---|---|---|---|
| full | 54.0 [44.3, 63.4] | | | | 15 % | 86 % | 3,643 / 2,874 | 1.000 |
| fastv33 | 42.0 [32.8, 51.8] | −12.0 [−22, −3] | 18 / 6 | 0.023 | 22 % | 79 % | 3,983 / 2,928 | 0.333 |
| dstp | 49.0 [39.4, 58.7] | −5.0 [−14, 4] | 12 / 7 | 0.36 | 19 % | 81 % | 3,896 / 2,816 | 0.392 |
| blank | 12.0 [7.0, 19.8] | −42.0 [−52, −32] | 43 / 1 | 5.1e-12 | 2 % | 98 % | 1,645 / 1,386 | 1.000 |

**Gate values:**
- `gate/fastv_minus_blank_points` 15.0, with CI [5.0, 25.0];
- `gate/verdict` image_matters, `gate/pass` true;
- `gate/max_hit_cap_rate` 0.26, so `gate/flag_truncation` is true;
- no unpaired items.

**Exploratory, not pre-registered** ([explore.py](explore.py), output in
[results/exploratory_2026-12-03.md](results/exploratory_2026-12-03.md)):
- **Most of FastV's loss is truncation.** Full gets 18 items right that FastV gets wrong, in each arm; on
  12 of them (vd) and 11 (vo), FastV hit the cap. Where neither hit the cap, median lengths are equal
  (vd 2,147 vs 2,140).
- **On items where no condition hit the cap:** on vd (n = 56), full 53.6, FastV 48.2, DSTP 48.2, blank 25.0.
  On vo (n = 62), 62.9, 53.2, 59.7 and 14.5. The subset is selected on an outcome.
- **By question type:** on vd, multiple choice (n = 57) scores full 71.9, FastV 49.1, DSTP 59.6, blank
  33.3. Free-form (n = 43, rule-scored lower bound) scores 20.9, 16.3, 14.0 and 2.3.
- **DSTP's trigger fires in almost every trace:**
  - 94 of 100 items on vd and 100 of 100 on vo;
  - a median of 15 (vd) and 34.6 (vo) triggers per 1,000 tokens, which is about 31 % and 73 % of steps
    inside a re-admission window;
  - mean visible fraction 0.366 and 0.392.
- **The trigger rate separates the items FastV damages:** AUROC 0.65 (vd, p 0.04–0.05) and 0.72–0.77
  (vo, p ≤ 0.002). It does not separate DSTP's own errors: AUROC 0.44 and 0.46.

## Gate decision

**G11 passed** (`gate/pass: true`, verdict `image_matters`). Recorded 2026-12-03 with evidence
`runs/E010-no-image-control/20261128-012946-analysis`.
- **Rule:** FastV − blank on vd = +15.0 points, against a pass threshold of ≥ 15 ✓.
- **Caveat 1:** the point estimate is exactly on the threshold, and the 95 % CI [5, 25] reaches the
  inconclusive band. The pre-registered rule uses the point estimate, so the pass stands.
- **Caveat 2, truncation flag:** FastV hits the 8,192 cap on 26 % of items, against the 15 % limit.
  Flagged to the human on 2026-12-03, before G12.

## Conclusion

- **Supported.** MathVerse Vision Dominant needs the image for this model: a gray image costs 30 points
  and leaves 20 %. MathVerse stays usable.
- **Pruning costs accuracy at the 8,192 cap:**
  - FastV at 33 % costs 15 points (vd) and 12 (vo). The earlier 4,096-cap run outside the repo found
    about 8.
  - DSTP costs 10 (vd) and 5 (vo, not significant).
- **Truncation.** About two thirds of FastV's loss are traces that hit the cap: pruning makes more traces
  run out, rather than making finished traces wrong. How much of the pruning cost is truncation is open
  (Q20); a higher-cap rerun of the capped items would answer it (human).
- **DSTP vs FastV.** DSTP's gain over FastV is not yet separated from its 3–6 % larger budget. G12's
  `fastv-matched` condition tests this.
- **Vision Only blank.** As expected, it removes the question: traces are short (1,645 tokens) and
  accuracy is 12 %.

### Note on the G11 statistic (2026-12-22, code review; after the decision, changes nothing)
The registered rule uses FastV − No image, which also shrinks when FastV itself damages the model. The contrast
that answers "does MathVerse need the image?" is Full − No image: +30 points. G11 passed at exactly +15.0 because
FastV lost 15. Cite Full − No image for that question (queue item P3).

### DSTP correction (2026-12-22; after the decision, G11 unaffected)
The `dstp` runs of 2026-11-27 re-selected tokens with one softmax over all visual tokens. The paper uses two
([decisions/0008](../../research/decisions/0008-pruning-faithfulness-gates.md), Correction). Their accuracy,
budget, cap rate and trigger counts above are that variant's. The verdict uses FastV − blank only.
Rerun, `dstp` only (the two arms may run at the same time):

```bash
./ck run E010 --only dstp --prefix vd- --set dataset.version=vision_dominant --gpus 0
./ck run E010 --only dstp --prefix vo- --set dataset.version=vision_only --gpus 0
```

The new runs use torch 2.11.0; the `full`, `fastv33` and `blank` runs above used 2.15.0. E013's `full` and
`fastv33` are on 2.11.0, on the 83 Vision Dominant problems that G11's `full` finished (queue item P8).
