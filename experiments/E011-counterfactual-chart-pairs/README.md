# E011: Counterfactual chart pairs under pruning

- **Created:** 2026-11-26 · **Status:** ☐ ready to run · **Gate:** G12 (the plan's gate 2)
- **Decision record:** [research/decisions/0008](../../research/decisions/0008-pruning-faithfulness-gates.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tiers:** gate only ([config.gate.yaml](config.gate.yaml)). Analysis: `python scripts/analyze_gates.py experiments/E011-counterfactual-chart-pairs/config.gate.yaml`.

## Pre-registration (written 2026-11-26, before any run; do not edit afterwards)

**Question.** When pruned accuracy looks fine, does pruning still lose the specific evidence? That is, does
the pruned model fail to notice a change in the image that flips the answer?

**Hypothesis.** The plan's problem statement: pruning breaks the visual evidence a reasoning step depends
on, and accuracy does not show it. If so, accuracy on single images stays close to full while the model
gives the same answer to both images of a pair more often.

### Design

- **Pairs.** 100 synthetic bar-chart pairs (`scripts/make_pairs.py --n 100 --seed 20261126`;
  `cuekeep.data.chart_pairs`):
  - **Construction.** Each pair is one table plotted twice by the same code, with fixed axis limits, size
    and dpi. One value differs, chosen so the gold answer flips.
  - **Question kinds.** 34 argmax, 33 argmin and 33 compare; vertical and horizontal bars alternate in
    blocks of three.
  - **Clear answers.** Both images have clear answers: the margin is ≥ 10 % for argmax/argmin, and the gap
    is ≥ 15 % of the maximum for compare. Value labels print the plotted values.
  - **Checked per pair.** Only pixels inside the edited mark (bar plus value label) differ.
  - **Size.** Images are 800 × 600 px, which gives 25 × 19 = 475 visual tokens.
  - **Pixel digest** on the laptop (matplotlib 3.10.7, FreeType 2.6.1): `e4d79f6e…8ec0`. A different digest
    on the server is reported; the per-pair checks still hold.
  - **ChartQA alternative.** ChartQA's underlying tables (Masry et al., Findings of ACL 2022; GPL-3.0)
    replace the synthetic tables only if the human clears their use before the run. That is recorded in
    the notebook before running; the construction and rules are the same.
- **Conditions** (both images of every pair):
  - `full`;
  - `fastv33` (keep 0.333, K 2);
  - `dstp` (`fastv33` plus τ 0.75 and L 20);
  - `fastv-matched`: FastV at the budget DSTP actually used, i.e. a keep ratio equal to the `dstp` run's
    mean visible visual-token fraction, re-measured here. It runs after `dstp`. It is needed so that DSTP's
    gain is not just extra tokens.
- **Model settings** as in E010: greedy, 8,192-token cap, seed 0, the default processor.
- **Metrics per condition:**
  - **single-image accuracy:** over 200 images;
  - **pair accuracy:** both images right, over 100 pairs;
  - **collapse rate:** the share of all pairs in which both images get the same extracted answer and that
    answer is right for one of them, so the model ignored the edit. The rate among pairs with at least
    one right answer is also reported.

### Decision rule (computed by `analyze_gates.py` into `gate/*`)

Each pruned condition c (`fastv33`, `dstp`, `fastv-matched`) is compared with `full`, paired over pairs:

- c1: single-image accuracy drops by ≤ 5 points;
- c2: pair accuracy drops by ≥ 10 points;
- c3: the collapse rate rises by ≥ 10 points.

| Outcome | `gate/verdict` | Action |
|---|---|---|
| Some c has c1 and (c2 or c3) | `hidden_failure` | Problem confirmed; G13 runs |
| Some c has c2 or c3, none has c1 | `uniform_damage` | Pair accuracy drops about as much as single accuracy: pruning hurts uniformly, and the hidden-failure story is weak. G13 still runs (the plan runs G13 on any pair or collapse gap) |
| No c has c2 or c3 | `no_gap` | Revisit the problem framing before spending more GPU time (human) |

- **What `gate/pass` means.** It is true when some c has c2 or c3, which unlocks G13.
- **DSTP vs `fastv-matched`.** If the bootstrap CI of the single-accuracy difference includes 0, DSTP's
  gain is its budget, not the trigger (`gate/dstp_gain_is_budget`). This is reported, not deciding.
- **Also reported:** truncation and `</think>` rates; mean output length; mean visible visual-token
  fraction; and examples where full is right on both images and a pruned condition collapses.

**Note, written before data.** If errors on the two images were independent, pair accuracy would fall
about twice as fast as single-image accuracy (p² vs p). Near 90 % accuracy, a 5-point single drop already
gives about 9 points of pair drop. So c2 alone is weak evidence of a hidden failure; c3 (collapse) is the
specific signal. The thresholds are kept as the plan gives them.

### Cost (estimate)

Chart answers are short, but thinking traces still run hundreds to a few thousand tokens. Assume about
1,000 tokens per image at about 50 ms per token per job: one condition (200 images) takes about 3 h.
`full`, `fastv33` and `dstp` run in parallel (about 3 h wall-clock), then `fastv-matched` (about 3 h).

## Runs

| Run dir | Condition | Date | Notes |
|---|---|---|---|
| | | | |

## Results

## Gate decision

## Conclusion
