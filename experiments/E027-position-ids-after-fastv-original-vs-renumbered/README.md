# E027: Position IDs after FastV pruning: original vs renumbered

- **Created:** 2026-12-23 · **Status:** ☐ pre-registered and built, not run.
- **Type:** finding study with **no gates** (human, 2026-12-23). No pass rule, and nothing waits on it.
- **Run:** `./ck smoke E027 --gpus 0`, `./ck run E027 --gpus 0`, `./ck report E027` ([config](config.gate.yaml); it
  has that name because `./ck run` reads it).
- **Provenance:** [provenance.yaml](provenance.yaml). Based on the human's draft of the same title. Changes to the draft
  are listed at the end.

## Pre-registration (written 2026-12-23, before any run)

**Questions.** After FastV keeps 25 % of the image tokens, each kept token carries a position ID, the original one or a
renumbered one.
1. Does the choice change grounding and reading accuracy, and does that depend on the model type (base, instruct,
   thinking)?
2. What does it do to the **reasoning traces** of thinking models (human, 2026-12-23: not known from prior work)?
   This part is exploratory, with one prediction: if the model reads positions from the IDs, RefCOCO boxes under
   `renum_grid` move left and up, the way the kept tokens moved.

**Hypotheses.**
- H-A: renumbering hurts grounding (RefCOCO) much more than reading (TextVQA), in every model.
- H-B: the damage is larger for thinking models. There is no measured basis for this yet. On these two tasks thinking
  traces are short (Qwen3-VL-4B-Thinking, full image: mean 232 tokens on RefCOCO and 199 on TextVQA, against 43 and 4
  for Instruct), so this compares thinking with not thinking, not long traces with short ones.

**Prior work.** LayerPos (arXiv 2609.23715) and StandIn (arXiv 2612.00844) compare original with consecutive positions
after pruning. The direction depends on the benchmark and setup. LayerPos uses no model with 3D positions, and
StandIn's Qwen2.5-VL table changes positions together with an attention bias. Read through a web-fetch agent on
2026-12-23: check the tables before citing.

**Models** (two families, both with 3D positions in the language model).

| Family | Base | Instruct | Thinking |
|---|---|---|---|
| Qwen3-VL-4B | none found | `Qwen/Qwen3-VL-4B-Instruct` | `Qwen/Qwen3-VL-4B-Thinking` |
| GLM-4.1V-9B | `zai-org/GLM-4.1V-9B-Base` | none | `zai-org/GLM-4.1V-9B-Thinking` |

GLM's report (arXiv 2507.01006) calls 9B-Base "the pre-trained base model". Base and Instruct are never compared inside
one family. Qwen3.5 has a 4B base, but some of its layers use linear attention, where FastV's mask cannot hide tokens.
Exact revisions are pinned in the config.

**Conditions.** FastV keeps 25 %, ranks with layer 1's attention and hides from layer 2 on (E017's setting). Positions
also change from layer 2 on, so the ranking sees original IDs and every pruned condition of a model keeps the same
tokens. `s` is the image's first position.

| Condition | Kept image tokens | Text after the image, and generated tokens |
|---|---|---|
| `full` | all tokens, original IDs | original |
| `orig` | original IDs | original |
| `renum_seq` | `s, s+1, ...` in image order, the same value on t, h and w | continue after the last kept token |
| `renum_grid` | h: rank of the token's row among rows that keep a token. w: its rank among the kept tokens of that row. t unchanged | resume after the new grid, by the model's own rule |
| `shift_only` | original IDs | start where `renum_seq` starts them |
| `orig-rerun` | a second run of `orig` | original |

In condition names `orig`, `seq`, `grid` and `shift` stand for `orig`, `renum_seq`, `renum_grid` and `shift_only`, and
`qt`, `qi`, `gt`, `gb` for Qwen thinking and instruct, GLM thinking and base.

**Data.** RefCOCO and TextVQA, the 100 items per dataset of E016 (`configs/eval/where_what.yaml`, seed 0). For long
traces, the two thinking models also run the 100 MathVerse Vision Dominant dev problems of E010 and E024. `shift_only` is
defined there but not run unless asked for. Greedy. Token cap 8,192 for thinking models and 512 for the others. All
conditions run fresh here. E016 and E017 serve as a check on Qwen's `full` and `orig`.

**Measures.** RefCOCO accuracy at IoU ≥ 0.5 and mean IoU. TextVQA official VQA accuracy. MathVerse accuracy (scorer 3).
Per item: output length, `hit_cap`, `think_closed`, parsed answer.

**Trace measures** (`src/cuekeep/eval/positions_analysis.py`). Each compares a condition with `orig` on the same item,
which keeps the same tokens.
- Length (geometric mean ratio), unfinished traces, loops (repeated 8-grams ≥ 50 % of the last 1,000 tokens).
- Share of traces that stay token for token the same, and where the others first differ.
- Attention on the image tokens a step can see, over the steps, at layer 18.
- Word lists, per 100 words of reasoning: "cannot see" phrases, re-checking, hedging, spatial words. They count
  phrases and do not understand them.
- RefCOCO, items `orig` gets right: the slope of the box's movement on the movement of the gold box's kept tokens in
  the packed grid. 0 means the box does not follow the IDs, 1 means it follows them fully.
- Paired traces of items that flip or split early, written to `traces.md` for reading by hand.

`orig-rerun` is the floor: a trace measure counts as changed by renumbering only if its interval excludes zero and the
change is larger than between the two identical runs.

**Analysis.**
- Full-image accuracy is read first. If a model cannot do a task with all tokens (a base model may not write a parsable
  box), its pruned rows are reported and not interpreted.
- Primary, per model and dataset: `renum_seq` − `orig` and `renum_grid` − `orig`. Paired bootstrap 95 % CI and exact
  McNemar, Holm over these contrasts.
- Parts of the effect: `shift_only` − `orig` (text moved), `renum_seq` − `shift_only` (image IDs),
  `renum_seq` − `renum_grid` (sequence or compacted grid). CIs only.
- H-A: the RefCOCO change minus the TextVQA change, per model, with its CI.
- H-B: thinking change minus instruct change (Qwen), and minus base change (GLM), on the same items.
- Trace length against the accuracy gap on thinking models (split at the median length).

**Resolution.** At 100 items a paired difference has a 95 % CI of about ±5 to ±10 points (E017: TextVQA FastV − full
+0.5 [−4.1, 5.0], RefCOCO −27 [−37, −17]). An interval that includes 0 is reported as unresolved, not as no effect.
Null results are reported.

**Cost.** RefCOCO and TextVQA: about 2 to 3 h for Qwen on one GPU, scaled from E017, and GLM is not measured. MathVerse
is the expensive part: about 5 M generated tokens, roughly 20 to 30 GPU-hours, scaled from E010's trace lengths and
speed. It runs last, so stopping there (`./ck stop E027`) keeps everything else.

## Built and checked (2026-12-23, laptop, tiny random models only)

- Renumbering: `src/cuekeep/conditions/positions.py`. On tiny Qwen3-VL and GLM-4.1V, `renum_grid` with every token kept
  reproduces the model exactly, the rotation a pruned layer receives matches hand written IDs, and decoding matches a
  teacher forced pass (`tests/test_positions.py`). Every prompt is checked against the assumed image numbering.
- GLM-4.1V adapter, answer and box tags, tiny GLM model. `./ck dryrun E027` runs all 58 conditions.
- **Not checked:** anything on real weights. In particular that GLM's boxes come out parsable, and whether GLM Base
  follows the prompts. `./ck smoke E027` shows both.

## Changes to the human's draft

- **Number:** E027.
- **No pass rules.** The draft's −10, ±3 and 5-point lines are not used. ±3 could not be shown at 100 items anyway.
- **`renum_grid` defined.** Removing only empty rows and columns would change almost nothing: with 25 % kept at random
  on E017's grids, 0.5 % of rows and 1.5 % of columns are empty on RefCOCO (0.04 % and 0.14 % on TextVQA). FastV's picks
  may cluster more (not measured).
- **Text positions made explicit.** The model puts the text after an image at `s + max(h, w)` of the grid (transformers
  5.23.0, Qwen3-VL and GLM-4V). The kept tokens outnumber the larger grid side on all 100 items of both datasets
  (median 3.8 and 5.5 times), so consecutive IDs run past that point and the text must move or overlap.
- **`shift_only` added,** to separate moving the text from renumbering the image.
- **`orig-rerun` added,** so that trace differences can be compared with run to run noise.
- **MathVerse added** for the thinking models, because traces on RefCOCO and TextVQA are about 200 tokens.
- **Trace measures added** (human, 2026-12-23).
- **GLM-4.1V added** as a second family (the human's two-model rule). It also supplies a base model.
- **Dependency met:** E016 passed on 2026-12-22.

## Runs

| Run dir | Date | Notes |
|---|---|---|
| | | |

## Results

## Conclusion
