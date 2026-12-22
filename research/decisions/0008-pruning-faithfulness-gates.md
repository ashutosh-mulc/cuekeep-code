# 0008: Go/no-go gates on the pruning-faithfulness problem (G11–G13) before any method

- **Date:** 2026-11-26
- **Status:** accepted. The plan and its thresholds are the human's; the implementation choices below
  are the agent's and are listed for the human to check.

## Context

The human's plan (2026-11-26, "Go/No-Go Gates: Experiment and Code Plan") states the problem as:
*pruning breaks the visual evidence a reasoning step depends on, and nothing detects it*. It asks
to decide cheaply whether that is real and measurable before building any method. It names three
gates, run on Qwen3-VL-4B-Thinking only:

1. a no-image control on MathVerse;
2. counterfactual chart pairs;
3. masking the evidence region from step t onward.

**Evidence the plan gives.**
- **An earlier MathVerse run,** outside this repo, with a FastV + DSTP harness on an A6000. There,
  FastV at 33 % cost about 8 points, where DSTP's Table 1 reports 61.29 → 32.23 for Qwen3-VL-4B, and
  41–42 % of traces hit the 4,096-token cap in every condition.
- **Tan et al. (arXiv 2604.12035).** Checked 2026-11-26. Its confidence claim is supported: on POPE
  with LLaVA-1.5-7B, confidence stays at the unpruned level when the queried object loses all its
  tokens. Its only no-image result is narrower than "answers from priors": LLaVA-1.5-7B gets 58.9 % on
  ScienceQA-IMG without the image vs 63.8 % with it.

**The plan's starting point is missing here.** It assumes an existing FastV/DSTP harness with per-step
logging. That harness is not in this repo or elsewhere on the laptop (checked 2026-11-26), so the
conditions are reimplemented here.

## Decision

1. **Gates and experiments.**
   - Ledger IDs: G11, G12 and G13 = the plan's gates 1, 2 and 3 (G1–G3 were already taken).
   - Experiments: E010 (no-image control), E011 (counterfactual chart pairs), E012 (evidence-mask timing).
   - Thresholds: as given by the plan, pre-registered in the READMEs.
   - Order: G11, then G12 regardless of G11, then G13 only on a G12 pair or collapse gap.
   - Out of scope: no method, no offloading or kernels, no second architecture, no training.
2. **The analysis-paper gates are deferred.** G8 and G9 ([0007](0007-pivot-to-analysis-paper.md))
   are not run, and G10 is superseded by G13, which uses the same evidence-masking design on chart
   pairs. E007–E009 stay reserved for them.
3. **Implementation choices** (`src/cuekeep/conditions/`). Each one the plan leaves open, or that
   differs from it:
   - **Pruning is KV masking,** not deletion. This is FastV's attention-mask variant; DSTP needs the KV
     kept to re-admit tokens. No memory or latency numbers come from these runs.
   - **FastV** follows the official code (pkunlp-icler/FastV, `LlamaModel.forward`, read 2026-11-26).
     It ranks by the last prompt token's attention at layer K−1 (softmax over all keys, mean over
     heads), keeps the top round(r · N_v), and masks the rest from layer K = 2 on. DSTP's appendix
     says FastV prunes "at the second layer".
   - **DSTP** follows arXiv 2604.12358 v2, Sec. 4 and Algorithm II; the algorithm box was read from a
     summary, not verbatim.
     - Detection runs only when no window is open. It compares the step query with the prefill query by
       the cosine of their attention over the *retained* tokens (Eq. 4–5) and fires if that is < τ = 0.75.
     - CPTS: the union of the prefill set with the step's top-k over all visual tokens (Eq. 6–7) is
       active for L = 20 steps, counting the trigger step. One step then reverts to the prefill set
       without detection, and detection resumes after it.
     - The same set applies to every layer ≥ K.
     - **Not specified by the paper; chosen here:** the signal is read at layer K−1 = 1 (FastV's
       ranking layer), and heads are averaged after the per-head softmax. The plan says DSTP is
       "unchanged" from the earlier harness, which could not be compared. If that harness reads the
       signal elsewhere, set `signal_layer`.
   - **G11 arms.** In MathVerse *Vision Only* the `question` field is empty, and the prompt says
     "According to the question shown in the image": the question and its answer choices are drawn in
     the image (checked on the dataset 2026-11-26). A blank image therefore removes the question, so
     blank-image accuracy sits at guessing level whatever the priors are, and the "priors" outcome is
     out of reach. The deciding arm is therefore *Vision Dominant*: the same problems, with the question
     and choices in the text and the essential conditions only in the diagram. The Vision Only arm is
     still run, as specified, for continuity with the earlier run at the 8,192 cap. **(human) to confirm.**
   - **Problems.** The first 100 of the repo's dev split of MathVerse's 788 problems. The earlier run's
     "seed 0" list is not here; `dataset.ids_file` reuses it if supplied.
   - **Collapse rate** is measured over all pairs: same extracted answer on both images, right for one.
     The rate among pairs with at least one right answer is also reported.
   - **G12's `gate/pass`** means a pair or collapse gap (≥ 10 points) for some pruned condition, which
     unlocks G13 as in the plan's order. The verdict label separates `hidden_failure` (single-image
     accuracy within 5 points) from `uniform_damage`.
   - **G13 details.** It uses the edited image of each pair, and the key region is the edited mark (bar
     plus value label) in that image. "Late" means masking from 0.5; "answer changed" is measured
     against the G12 full run on the same image.
   - **Charts** are synthetic by default. ChartQA's tables are GPL-3.0, ship only in the GitHub folder
     or the HF zip, and have an undocumented CSV layout (checked 2026-11-26). The ChartQA reader is
     tested on made-up files only.
   - **Outputs.** The plan's `gate1/`, `gate2/`, `gate3/` folders are `runs/E010…/`, `runs/E011…/` and
     `runs/E012…/`, with one run directory per condition. Each holds `results.jsonl` and
     `run_config.json`; full texts, token ids and per-step logs go in `.gz` files, which stay on the
     server.
   - **Parallelism.** `scripts/run_conditions.py --jobs 4` (JOBS). The server is a shared H100 80 GB,
     not the plan's A6000.

## Consequences

- **Cost.** At 8,192 tokens, G11 is far above the plan's 2 GPU-hours: about 6 h wall-clock per arm with
  4 jobs. G12 takes about 6 h wall-clock and G13 about 1 h. To be recomputed from the first runs.
- **Noise.** The thresholds near it (n = 100 in G11, n = 30 in G13), and the independence caveat on
  G12's pair-accuracy criterion, are noted in the READMEs before any data.
- **Framing.** The analysis-paper framing ([overview.md](../overview.md)) stands; this plan tests the
  premise of its RQ3 first.

## Correction (2026-12-22): how DSTP re-selects tokens

The first implementation ranked the visual tokens with **one** softmax over all of them when the trigger fired.
The paper (arXiv 2604.12358 v2, Sec. 4.2) builds the score as `[a_pruned, a_reserved]` (Eq. 6), and computes the
reserved part "using Eq. (4)" (Algorithm II, line 17): **two** softmaxes, one over the retained keys and one over
the reserved keys, concatenated. The choice was never recorded here, because Algorithm II had been read from a
summary. Both texts were re-read from the arXiv HTML on 2026-12-22.

- **Code now:** `reselect="per_set"` (the default, and stated in the configs of E010, E011, E015 and E020). `reselect="joint"` is the
  old rule, kept to reproduce the old runs. Rows and run configs record which one ran.
- **A consequence of the paper's rule:** each softmax sums to 1, so at least one retained token is in the top-k.
  A trigger re-admits at most k − 1 tokens (the old rule could re-admit k).
- **Still our own reading:** the paper never writes the reserved equation out and has released no code. It also
  names no layer for the signal and no head aggregation (unchanged here: layer K − 1, mean after the softmax).
- **Unchanged:** the trigger (RISD, Eq. 4–5, τ), the 20-step window and the reversion. FastV, the blank and mask
  conditions, E014's simulated trigger and E021's score are not touched.
- **Runs made with the old rule:** E010 `dstp` (both arms), E011 `dstp` and `fastv-matched` (its budget comes
  from `dstp`), E015 `dstp`. No E020 result has reached the laptop.

## Correction (2026-12-23): when DSTP's window starts

Our window covered the trigger step l and the L - 1 steps after it. Fig. 6(b) of the paper feeds the set chosen at step l
to step l+1, and Algorithm II does not say which step comes first, so the figure decides.

- **Code now:** `apply_from="next"` (the default, stated in every DSTP config): the set is used at steps l+1 to l+L.
  `apply_from="same"` reproduces the old runs. Trigger steps follow the same schedule under both.
- **Runs made with the old timing:** every DSTP run so far (E010, E011, E015), which also used the old one-softmax rule.
- The effect on accuracy has not been measured.
