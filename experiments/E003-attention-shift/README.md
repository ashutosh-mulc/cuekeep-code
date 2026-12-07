# E003: Attention shift during decoding

- **Created:** 2026-11-12 · **Status:** ☐ planned · **Resolves:** gate G3; hypothesis H2; Q3
- **Provenance:** [provenance.yaml](provenance.yaml)
- **Tiers:** gate G3 ([config.gate.yaml](config.gate.yaml), requires G1) → main ([config.main.yaml](config.main.yaml), requires G3).

## Pre-registration (written 2026-11-12, before any run)

**Question.** Does the set of image regions a thinking trace attends to change during decoding? If a
set chosen once serves the whole trace, recalling regions has nothing to add over pruning once.

**Hypothesis (H2).** It changes: an oracle that re-picks the top regions at every step covers clearly
more visual attention mass than a set fixed after the first steps. A set picked one step earlier
covers almost as much as the oracle, so paging with a 1-step lookahead can track the need.

**Method.** From the shared dump (true keys, true queries, text summary), compute each step's exact
region attention mass, summed over heads. At a budget of a fraction f of the regions, compare the
coverage of visual attention mass by:
- **static:** top regions over the first 5% of sampled steps, then fixed (the best case for pruning once);
- **lagged:** the previous sampled step's top regions;
- **dynamic:** the current step's top regions (oracle).

### Gate tier (G3)

- **Sample.** The gate dump (shared with E001): 8 ScreenSpot-Pro + 8 MathVista dev samples × 6 layers
  × 64 spread steps; plus dense windows of 256 consecutive steps for 2 + 2 samples.
- **Capture (added 2026-11-15, before any real run).** `scripts/dump_visual_kv.py configs/dump/gate.yaml`.
  Each trace is generated with the model's own decoding and a per-sample seed; one teacher-forced pass
  over prompt + trace then records the decode queries, visual K/V and text-key summary (tested on a
  tiny Qwen3-VL to reproduce greedy decoding token for token, and to reconstruct the model's attention
  output to float32 round-off). ScreenSpot-Pro is prompted with the benchmark's GUI-click prompt
  (VLMEvalKit's), not the bare instruction used in E000. MathVista uses its `query` field.
- **Pass criteria** (computed into `summary.json` as `gate/*`):
  1. At f = 10% and g = 4, the median (dynamic − static) coverage over spread units is ≥ 0.10 on at
     least one dataset.
  2. On the dense windows, 1-step-lagged coverage is within 0.05 of dynamic.
- **On fail.** Gap < 0.05 on both datasets (`gate/kill`): (human). Recall has no edge over pruning
  once, and the project needs redirecting before any paging code is written. Gap between 0.05 and
  0.10 (`gate/marginal`): (human). Criterion 2 alone: paging needs a predictive score or a longer
  residency; (human).
- **Unlocks.** The main tier; gate G7; together with G2, the masked-simulation hook.

### Main tier (held by G3)

- **Requires gates.** G3.
- **Sample.** The main dump: 30 + 30 test samples × 13 layers.
- **Success criteria.** The gap holds on test samples; reported by layer, dataset and trace position
  (early / middle / late), with turnover and the share of late needs never in the static set. This
  is the paper's motivation figure.

## Runs

| Run dir | Tier | Date | Overrides | Notes |
|---|---|---|---|---|
| `runs/E003-attention-shift/20261116-012421-gate` | gate | 2026-11-16 | `dump_path=runs/gate-dump` | Commit `1053902`, local server changes |
| `runs/E003-attention-shift/20261116-022614-gate` | gate | 2026-11-16 | same | same |
| `runs/E003-attention-shift/20261116-033342-gate` | gate | 2026-11-16 | same | same |
| `runs/E003-attention-shift/20261116-040450-gate` | gate | 2026-11-16 | same | same |
| `runs/E003-attention-shift/20261116-045126-gate` | gate | 2026-11-16 | same | same |
| `runs/E003-attention-shift/20261116-051430-gate` | gate | 2026-11-16 | same | same |

All six runs have the same config and the same 16 samples, which give 864 units each, yet their numbers
differ. Each took about 20 s and they are about an hour apart, which fits the dump being re-captured before
each run. The dump, the server's local changes and its notes did not come back, so it is unknown which run
was meant to count. Decoded on the laptop from the server's report. Curated summaries are in [results/](results/).

## Results

Gate values (at f = 10 %, g = 4; spread units for the gaps, dense windows for lag-1):

| Run | Gap, MathVista | Gap, ScreenSpot-Pro | Lag-1 gap | c1 | c2 | `gate/marginal` | `gate/pass` |
|---|---|---|---|---|---|---|---|
| 01:24 | 0.057 | 0.047 | 0.045 | ✗ | ✓ | true | false |
| 02:26 | 0.055 | 0.049 | 0.046 | ✗ | ✓ | true | false |
| 03:33 | 0.054 | 0.048 | 0.043 | ✗ | ✓ | true | false |
| 04:04 | 0.079 | 0.105 | 0.080 | ✓ | ✗ | false | false |
| 04:51 | 0.044 | 0.084 | 0.039 | ✗ | ✓ | true | false |
| 05:14 | 0.051 | 0.079 | 0.037 | ✗ | ✓ | true | false |

`gate/kill` is false in every run.

In the first run, pooled over datasets at g = 4, the spread units at a 10 % budget show:
- coverage: static 0.39, lag-1 0.37, dynamic 0.46;
- turnover of the top set between sampled steps: 0.41;
- visual attention mass: 11.2 early vs 9.9 late (summed over heads).

## Gate decision

**G3 not decided** (2026-12-03).
- No run passes, and none triggers the kill rule.
- Five runs fall in the marginal band, which the rule gives to the human.
- One run meets c1 and fails c2.

The human dropped paging on 2026-12-03 ([decisions/0009](../../research/decisions/0009-drop-paging-focus-attention-and-dstp.md)),
so the decision is moot. G3 stays `pending` with this note in the ledger.

## Conclusion

- **H2 is not supported at the pre-registered bar.**
  - Re-picking regions at every step covers only about 5–8 points more attention mass than a set fixed
    early, against the 10 points the bar requires.
  - In 5 of 6 runs, a one-step-late set tracks the oracle within 0.05.
- **Reproducibility.** Runs with identical configs disagree by up to 0.06 in the gap. A future attention
  analysis must pin and keep the dump, or record what is regenerated.
- **For the analysis direction:** attention shift during decoding exists but is modest for this model.
  That is DSTP's premise.
