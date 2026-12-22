# E011: Counterfactual chart pairs under pruning

- **Created:** 2026-11-26 · **Status:** ✗ G12 failed (`no_gap`), recorded 2026-12-08 · **Gate:** G12 (the plan's gate 2)
- **Decision record:** [research/decisions/0008](../../research/decisions/0008-pruning-faithfulness-gates.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tiers:** gate only ([config.gate.yaml](config.gate.yaml)). Run: `./ck run E011`; analysis: `./ck analyze E011` (also run by `./ck run` at the end).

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

All runs used the pre-registered config (`config.gate.yaml`), commit `5b78308` with local server changes
(`git_dirty`), on one shared H100. The pairs' pixel digest matched the laptop (`e4d79f6e…8ec0`).

| Run dir | Condition | Date | Notes |
|---|---|---|---|
| `20261127-194228-full` | full | 2026-11-27 | **Counted.** 10 min |
| `20261127-194228-fastv33` | fastv33 | 2026-11-27 | **Counted.** 33 min |
| `20261127-194228-dstp` | dstp | 2026-11-27 | **Counted.** 13 min |
| `20261127-201548-fastv-matched` | fastv-matched (keep 0.3732) | 2026-11-27 | **Counted.** 12 min |
| `20261127-202749-analysis` | analysis | 2026-11-27 | **Counted.** `no_gap` |
| `20261207-105647-{full,fastv33,dstp}` | repeat | 2026-12-07 | Same config; 4.3–4.8 h, because it shared the GPU with the next set |
| `20261207-121534-{full,fastv33,dstp}` | repeat | 2026-12-07 | Same config, launched while the set above was running; 2.9–3.5 h |
| `20261207-121634-fastv-matched` | — | 2026-12-07 | Failed after 2 s: it pointed at the `dstp` run above before that run had finished |
| `20261207-181029-fastv-matched` | repeat | 2026-12-07 | 1.5 h |
| `20261207-154535-analysis`, `20261208-134821-analysis` | analyses of the repeats | 2026-12-07/08 | Both `no_gap` |

The first complete set counts because it came first; the repeats were launched again on 2026-12-07 without
knowing that the 27 Nov set had finished. They are not a choice among outcomes: all three give the same
verdict. Launches at 09:56 and 10:04 on 2026-12-07 failed at once (no CUDA in that session) and left no run
folders. Test folders (`pt…`, `cuda-dryrun-*`) from the server are not kept.

## Results

From `20261127-202749-analysis`, recomputed with the current code on 2026-12-08 (identical). Curated
copies are in [results/](results/).

| Condition | Single-image acc % [CI] | Pair acc % [CI] | Collapse % [CI] | Hit cap % | Mean tokens | Visible visual frac |
|---|---|---|---|---|---|---|
| full | 100.0 [98.1, 100.0] | 100.0 [96.3, 100.0] | 0.0 [0.0, 3.7] | 0.0 | 116 | 1.000 |
| fastv33 | 98.5 [95.7, 99.5] | 98.0 [93.0, 99.4] | 0.0 [0.0, 3.7] | 1.5 | 251 | 0.333 |
| dstp | 99.5 [97.2, 99.9] | 99.0 [94.6, 99.8] | 1.0 [0.2, 5.4] | 0.0 | 123 | 0.373 |
| fastv-matched | 100.0 [98.1, 100.0] | 100.0 [96.3, 100.0] | 0.0 [0.0, 3.7] | 0.0 | 124 | 0.373 |

Paired against full (points, bootstrap 95 % CI):

| Condition | Single drop | Pair drop | Collapse rise | c1 (≤ 5) | c2 (≥ 10) | c3 (≥ 10) |
|---|---|---|---|---|---|---|
| fastv33 | +1.5 [0.0, 4.0] | +2.0 [0.0, 5.0] | +0.0 [0.0, 0.0] | ✓ | ✗ | ✗ |
| dstp | +0.5 [0.0, 1.5] | +1.0 [0.0, 3.0] | +1.0 [0.0, 3.0] | ✓ | ✗ | ✗ |
| fastv-matched | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | +0.0 [0.0, 0.0] | ✓ | ✗ | ✗ |

- **The full model is at ceiling.** It gets all 200 images right, and its traces are short: median 119
  tokens, at most 173, and every trace closes `</think>`. The cost estimate assumed about 1,000 tokens.
- **FastV's three errors are all traces that hit the 8,192 cap**; its median trace is still 120 tokens.
  So, as on MathVerse (G11), the loss shows up as runaway traces rather than wrong answers.
- **DSTP vs budget-matched FastV:** single −0.5 [−1.5, 0.0], pair −1.0 [−3.0, 0.0];
  `gate/dstp_gain_is_budget` is true.
- **The one collapse:** DSTP on `p075-syn20261126-0112-argmax` answered "Birch" on both images
  (gold Birch → Maple).
- **Repeats** (same config, 2026-12-07): the same verdict. Per condition, the answers agree with the
  counted set on 198–200 of 200 images; trace lengths differ on 2–18 % of items (bf16 GPU
  nondeterminism). FastV33 scored 197 and 196 correct in the repeats, against 197 here.

## Gate decision

**G12 failed: `no_gap`** (`gate/pass` false), recorded 2026-12-08 with `scripts/gate.py`. No pruned
condition has c2 or c3. G13 (E012) is not unlocked. The pre-registered action is to revisit the problem
framing before spending more GPU time; that decision is the human's.

## Conclusion

On these synthetic bar charts the model reads the answer almost at once (about 120 tokens of thinking) and
is always right. Keeping a third of the image tokens barely changes that, with or without DSTP. So this
task cannot show pruning hiding a failure: there is no long reasoning for pruning to break. A likely
reason, not tested here, is that the printed value labels let the model read the edited bar from very few
tokens. This is a result about the task as well as about
pruning: on easy, short-trace perception, 33 % pruning is harmless.

### DSTP correction (2026-12-22; after the decision)
`dstp` re-selected tokens with one softmax over all visual tokens; the paper uses two
([decisions/0008](../../research/decisions/0008-pruning-faithfulness-gates.md), Correction). `fastv-matched`
took its budget from that run, so both are affected. Rerun all four conditions (about 33 min the first time):
`./ck run E011 --gpus 0`. Until then the DSTP and budget-matched numbers above are the old variant's.
