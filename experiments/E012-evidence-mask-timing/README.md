# E012: Evidence-mask timing

- **Created:** 2026-11-26 · **Status:** ☐ held: G12 failed (`no_gap`); the timing question moved to G14 / E013 (decisions/0011) · **Gate:** G13 (the plan's gate 3)
- **Decision record:** [research/decisions/0008](../../research/decisions/0008-pruning-faithfulness-gates.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tiers:** gate only ([config.gate.yaml](config.gate.yaml)). Run: `./ck run E012`; analysis: `./ck analyze E012` (also run by `./ck run` at the end).

## Pre-registration (written 2026-11-26, before any run; do not edit afterwards)

**Question.** When in a trace does the model depend on the image? If the key evidence disappears partway
through reasoning, does the answer change? Is that dependence front-loaded, or spread across the trace?

**Hypothesis.** None stated; the decision rule distinguishes the two readings. Front-loaded dependence
would mean that once the model has read the evidence it carries it in the text. Spread dependence would
support detecting evidence loss at decoding time.

### Design

- **Items.** From G12's `full` run (`source_run`), the first 30 pairs, in pair order, that the full model
  answers right on *both* images. G13 uses the **edited** image of each pair: there the edited mark
  decides the answer by construction. If fewer than 30 pairs qualify, all that do are used, and the run
  summary records it.
- **Key region.** The edited mark (bar plus value label) in the edited image, mapped to every merged visual
  token cell it overlaps (`cuekeep.conditions.regions`). On 800 × 600 charts that is 25 × 19 cells.
- **Random region (control).** A region of the same cell shape, placed uniformly at random among the
  placements that do not overlap the key region, seeded by the item id.
- **Mask time.** The mask starts at decode step t = floor(f × T_ref), with f ∈ {0, 0.25, 0.5, 0.75}, where
  T_ref is the G12 full run's output length on that image. From t on, the region's KV entries are hidden
  from every query in all layers, by masking through the same attention kernel.
  - Step s is the query that predicts generated token s, so f = 0 hides the region from every generated
    token. The prompt's own text tokens still read the image during prefill.
  - Steps before t are untouched, and run bit for bit as in the unmasked model (tested).
- **Conditions.** `full` (rerun, to check determinism against G12), `key-f0/f25/f50/f75`, and
  `rand-f0/f25/f50/f75`: 9 × 30 = 270 generations. Greedy decoding, 8,192-token cap, seed 0.
- **Per-step logs** (`steps.jsonl.gz`, kept for later analysis, not part of the gate). For every step at
  layers 1, 18 and 35:
  - DSTP's RVIS score: the cosine to the prefill anchor's attention over visual tokens, unpruned;
  - the attention mass on the key region, from unmasked logits;
  - the next-token entropy.
- **Metric.** The answer changed: the extracted answer differs from the G12 full run's on the same image.

### Decision rule (computed by `analyze_gates.py` into `gate/*`; "late" means masking from 0.5 on)

| Outcome | `gate/verdict` | Action |
|---|---|---|
| Key region from 0 changes no more answers than the random region from 0 | `mapping_or_task_wrong` (`gate/pass` false) | Draw the box-to-token mapping on 3 items; fix the mapping or the task before continuing |
| Key from 0 > 20 % and key from 0.5 < 5 % | `front_loaded` | Dependence is front-loaded (human: what it means for the direction) |
| Key from 0.5 > 10 % | `spread` | Dependence is spread across the trace: supports decoding-time detection as the direction |
| Otherwise | `intermediate` | Report it (human) |

- **What `gate/pass` means.** It is true when the key region beats the random region at f = 0, i.e. the
  measurement is valid. The direction itself is the human's call.
- **Also reported:**
  - the change rate per region and time, with Wilson CIs;
  - key − random per time, with a paired bootstrap;
  - the share of runs whose tokens before t match the reference trace (`prefix_intact`);
  - how often the full rerun reproduces G12's answer and trace.
- **Noise (noted before data).** With n = 30, the 5 % threshold means at most one changed answer and the
  10 % threshold means more than three. The verdict is printed with the CIs.

### Cost (estimate)

270 generations of about 1,000 tokens at about 50 ms per token per job: about 3.8 h of decoding in total,
about 1 h wall-clock with `--jobs 4`.

## Runs

| Run dir | Condition | Date | Notes |
|---|---|---|---|
| | | | |

## Results

## Gate decision

## Conclusion
