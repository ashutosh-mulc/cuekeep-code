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
| | | | | |

## Results

## Gate decision

## Conclusion
