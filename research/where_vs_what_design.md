# "Where" vs "what" under visual-token pruning in a reasoning VLM: the design as built (2026-12-17)

The human's plan "Narrow experimental design: 'where' vs 'what' under visual-token pruning in a reasoning VLM"
(17 Dec 2026) is the source. This file records it as built here: experiment and gate IDs, what each run reads,
and every point where the build had to interpret or adapt the plan. The thresholds are the human's and are not
changed here. Decision record: [decisions/0012](decisions/0012-where-vs-what.md).

## The question

Attention-ranked pruning (FastV) seems to keep *what* is in the image but lose *where* it is. In the human's
test 2 (21 Oct, another harness, Qwen2.5-VL-7B, short answers), FastV at 25 % kept TextVQA (77.8 vs 76.4 full)
but halved RefCOCO (40.6 vs 90.2). Its boxes were about 30 % smaller, and the bottom edge was lost at every
height. Three questions follow:
- Does the split hold in a reasoning model?
- Does reasoning on top of perception change it?
- Is the *where* loss caused by *which* tokens are kept (selection) or by *how many* (budget)?

The step back (2026-12-16) and DSTP's busy, unselective trigger (G11, G12) are why the project narrows here.
DSTP makes the evidence more local, and *where* is the kind of evidence that locality could lose.

## Tasks: a 2 × 2 (100 items each for the gates, seed 0; 300 to confirm = the same permutation's first 300)

| | Perception only | Perception + reasoning |
|---|---|---|
| **Where** (extent, position, instances) | W1 `refcoco`: RefCOCO val, one box, Acc@IoU ≥ 0.5 | W2 `countbench`: CountBenchQA, exact count |
| **What** (reading text and values) | R1 `textvqa`: TextVQA val, official 10-answer VQA accuracy | R2 `chartqa`: ChartQA test, human split, relaxed accuracy (5 %) |

Loaders: `cuekeep/data/wherewhat.py`. Scorers: `cuekeep/eval/wherewhat_scoring.py`. Hub revisions are pinned in
`configs/eval/where_what.yaml`.

| Dataset | Hub source (checked 2026-12-17) | Notes |
|---|---|---|
| RefCOCO val | `lmms-lab-encoder/RefCOCO` (the `lmms-lab/RefCOCO` name redirects there), 8,811 rows | One object per row. Expression = `answer[0]` (as lmms-eval's REC task). `bbox` = COCO [x, y, w, h]. The image is the plain COCO image (checked: no drawn region). |
| TextVQA val | `lmms-lab-encoder/textvqa`, `validation`, 5,000 rows | 10 reference answers |
| CountBenchQA | `vikhyatk/CountBenchQA`, `test`, 491 rows | Images are stored in the dataset; the datasets server reports 0 missing of 491, so nothing has to download separately. Counts 2–10. |
| ChartQA test | `HuggingFaceM4/ChartQA`, `test`, 2,500 rows | `human_or_machine` = human: 1,250 rows. The dataset card says GPL-3.0; it is used for evaluation only. |

### Dataset clearance (company rule: an open dataset is fine if a big-tech paper used it from 2023 on)

| Dataset | Evidence | Status |
|---|---|---|
| RefCOCO | Amazon, Perceptio (arXiv 2603.18795, 2026), in the human's plan | OK |
| ChartQA, CountBenchQA, SpatialSense VQA, BLINK | Google DeepMind, Gemma 3 report (arXiv 2503.19786) and model card, in the human's plan | OK |
| TextVQA | Gemma 3 model card (ai.google.dev/gemma/docs/core/model_card_3), read 2026-12-17: "TextVQA" (IT models) and "TextVQA (val)" (PT models) are in its multimodal tables | **OK (checked 2026-12-17)** |

### Prompts

- RefCOCO: `Locate "<expression>" in the image, output its bbox coordinates using JSON format.` This follows the
  Qwen3-VL grounding cookbook's single-object prompt ("Locate the top right brown cake, output its bbox
  coordinates using JSON format."). The cookbook (read 2026-12-17) says Qwen3-VL gives `{"bbox_2d": [x1, y1,
  x2, y2]}` on a 0–1000 scale relative to the image's width and height, and swaps reversed corners.
- TextVQA and ChartQA: the question, then `Answer the question using a single word or phrase.` (lmms-eval's prompt).
- CountBenchQA: the question, then `Answer with a single number.`

## Models

- Primary: Qwen/Qwen3-VL-4B-Thinking: greedy decoding, 8,192-token cap. The answer is the text after
  `</think>`. A trace that hits the cap has no answer and scores 0; the finished-thinking rate is logged.
- Control: Qwen/Qwen3-VL-4B-Instruct (Hub revision ebb281ec, Apache-2.0): greedy, 512-token cap. The whole
  output is the answer.
- InternVL3.5 only after H1 and H2 hold (out of scope here).

## Conditions (25 % average visual-token budget)

| Condition | Kind | As built |
|---|---|---|
| Full | `full` | reference |
| No image | `blank_image` | a grey image of the same size |
| Random 25 % | `random` | A uniform random set, fixed per item, with FastV's count round(0.25·N). Masked exactly as FastV masks (layers ≥ 2, every query row, the prompt included). |
| FastV 25 % | `fastv` | Existing; ranks at layer 1 from the last prompt row and masks from layer 2 (E010's settings) |
| DivPrune 25 % | `divprune` | Greedy max-min diversity under cosine distance over the projector output (Alvar et al., CVPR 2025, arXiv 2503.02175, Algorithm 1; written from the paper, no code copied). Masked as FastV masks (see deviations). |
| Downsample to 25 % tokens | `downsample` | The image is resized to the merged grid closest to 25 % of the full grid's tokens, each side within one cell of half. The processor's minimum-pixel floor (65,536 px = 64 tokens) is lowered for that image only, so small images are not scaled back up. The measured token share is the budget. |
| DSTP on FastV | `dstp` | Existing (E010's settings: τ 0.75, window 20, signal at layer 1), from FastV 25 %; against FastV at DSTP's **measured** mean visible share (`keep_ratio_from_run`) |

**Budget accounting.** The budget is `visible_visual_frac`: the mean, over generated steps, of the share of
visual tokens visible in the layers the condition masks. For Downsample it is the token count fed ÷ the full
token count. The nominal ratio is not used.

**Kept-token map.** Every Random, FastV, DivPrune and DSTP item logs its kept set (`kept` in
`steps.jsonl.gz`, kept on the server). On RefCOCO, each row also gets the share of the GT box's merged cells
that are kept:
- `cover_interior`: the box without its outermost ring of cells;
- `cover_border`: that ring;
- `cover_outside`: cells outside the box.

Prediction: FastV keeps the interior and drops the border; DivPrune keeps both.

## Gates (ledger IDs G17–G21: the plan's G0–G4 collide with the existing ledger)

| Plan | Ledger | Experiment | Runs here | Reads from | Decision rule (the human's) |
|---|---|---|---|---|---|
| G0 | **G17** | [E016](../experiments/E016-where-what-floor/) | Full and No image × 4 datasets × 2 models (16 conditions) | — | Keep a dataset only if Full − No image ≥ 20 points (Thinking). Re-estimate the later gates from the measured traces. Passes when W1 and R1 are kept. |
| G1 (H1) | **G18** | [E017](../experiments/E017-where-what-h1-split/) | Thinking; W1, R1 × Random, FastV (4) | E016's Full | H1 holds if FastV − Full ≤ −15 on W1 and ≥ −3 on R1. If the W1 loss is < 10: stop, negative result. Otherwise borderline. |
| G2 (H2) | **G19** | [E018](../experiments/E018-where-what-h2-reasoning/) | Thinking: W2, R2 × Random, FastV. Instruct: all 4 × Random, FastV (12) | E016's Full and No image | The split survives reasoning if (ΔW2 − ΔR2) ≤ −10 (Thinking; Δ = FastV − Full). Thinking "rescues" if its W2 loss is ≥ 10 points smaller than Instruct's. Passes = survives. |
| G3 (H3) | **G20** | [E019](../experiments/E019-where-what-h3-selection/) | Thinking; all 4 × DivPrune, Downsample (8) | E016's Full, E017's and E018's FastV | Selection problem if one method recovers ≥ half of FastV's loss on both W cells while staying within 3 points of FastV on both R cells. Passes = selection. |
| G4 (H4) | **G21** | [E020](../experiments/E020-where-what-h4-restoration/) | Thinking; W2, R2 × DSTP, FastV at DSTP's budget (4) | — | Restoration does not fix *where* if DSTP's gain on W2 is < 3 points. Passes = fixes. |

**Since 2026-12-22 (decision 0015):** G19 failed, so G20 runs on W1 and R1 only (E019 Amendment 2) and G21 is not run.
**Since 2026-12-24:** G20 failed (`budget`) and G24 (E023, rerun noise) passed. Numbers in [results.md](results.md).

Order: G17 → G18 → G19 → {G20, G21} (`requires_gates`). No condition is run twice: later gates read the
earlier gates' Full (and FastV) runs, because two greedy runs on the server do not reproduce each other
exactly (Q26).

**Statistics** (`cuekeep/eval/wherewhat_analysis.py`). Every comparison is paired by item:
- the difference of mean scores in points, with a percentile bootstrap 95 % CI over items;
- an exact two-sided sign test on the items whose scores differ (the exact McNemar test for 0/1 scores);
- Holm adjustment within each gate.

The rules use the point estimates, as the plan writes them; the CIs and adjusted p-values are reported beside
them. Cross-dataset contrasts (ΔW2 − ΔR2) resample each dataset's items separately. Instruct's minus Thinking's
W2 loss is paired per item, since both models ran the same items.

**RefCOCO box diagnostics** (reimplemented; the plan's `analyze2.py` is not in this repo). Each condition's
boxes are compared with Full's on the same items, all in 0–1000 coordinates:
- the median IoU with Full;
- the median area ratio;
- the mean signed shift of each edge (left, top, right, bottom), grouped by the vertical third of Full's box
  centre. This is how test 2 found the bottom edge lost at every height.

## What each outcome means (the plan's table)

| Result | Reading | Next step |
|---|---|---|
| H1 fails | "Keeps what, drops where" is not general (Qwen3-VL's DeepStack or resolution may protect location) | Negative result; pick a different failure to chase |
| H1, H2 hold; H3 holds | Attention selection loses extent; reasoning does not recover it; coverage fixes it | Method: coverage/extent-aware selection; then InternVL3.5 |
| H1, H2 hold; H3 fails | "Where" needs dense detail everywhere, not smarter selection | Method: coarse full-image context + fine detail on demand |
| H4: DSTP fixes W2 | Restoration recovers location when budget matches | Study when restoration fires on W2 traces |
| H4: DSTP does not | Consistent with the blind-trigger finding | Trigger design becomes part of the method |

Out of scope until the gates pass: MathVerse, step-level KV masking, InternVL3.5, multi-image or video, the 50 %
budget (only for a borderline gate result), and building any method.

## Interpretations and deviations (decided while building; the human can overrule any of them)

1. **Gate IDs.** G17–G21 and experiments E016–E020, because G0–G4 already exist in the ledger.
2. **Random and DivPrune share FastV's masking.** They hide the same count, from the same layer (2), from every
   query row. Only *which* tokens are kept differs, so H3 compares selection at equal budget and depth.
   DivPrune as published prunes before the LLM ("layer 0"). `k_layer: 0` is supported if the human prefers that.
3. **Downsample** changes every layer by construction: fewer tokens, all visible. Its measured token share is
   reported against FastV's and should be about 0.25. The processor's pixel floor is lowered for the
   downsampled image (above).
4. **"Within 3 points of FastV on both R cells"** is read as method ≥ FastV − 3. Doing better than FastV on
   reading is allowed.
5. **G18's three outcomes.** Holds (both rules); negative (W1 loss < 10); otherwise borderline. Borderline is
   the case for which the plan allows a 50 % budget run (human).
6. **G19.** H2 "holds" (as in the outcome table) means the split survives reasoning. Rescue is a second,
   reported reading. If W2 or R2 fell below G17's floor, G19 reports `floor_failed`. The plan's backup for W2
   is SpatialSense VQA; its loader is not built (only if needed).
7. **G20.** If FastV lost nothing on a W cell, there is no loss to recover there, so neither method can meet
   the rule (reported as `no_fastv_loss_on`).
8. **Answer extraction for the thinking model.** The short answer is the last `\boxed{}`, else the text after
   a final "answer is / answer:", else the last line. TextVQA's normalisation is the official one, but its
   contraction table holds only the common entries. ChartQA also tries the answer's only number if the
   literal match fails. These choices are the same in every condition, so the paired differences do not
   depend on them; G17's smoke run shows real answers before the long run.
9. **Hardware and time.** The plan assumed one A6000 at 13.9 tokens/s per job. Our shared H100 ran E013 at
   about 20 tokens/s per job with 4 jobs. The plan's ~800-token traces are a guess; G17 measures the real
   lengths and prints an estimate for each later gate.
   - G17: about 2–5 h (800 Thinking traces of 800–1,500 tokens, plus 800 short Instruct answers).
   - G18: about 1–2 h. G19: about 2–3 h. G20: about 2–4 h. G21: about 1–2 h.
10. **Test 2 and stage 1 sources** (`claude/experiments-2026-10-21-...`, `...-10-30-...`, `analyze2.py`) are
    from another harness and are not in this repo. Their numbers are quoted from the human's plan only.

## Item-level filter (2026-12-22, the human's walkthrough)

The human asked for a filter on items, not on tasks, from E016 on. G17 kept or dropped a whole task on a 20-point
gap between Full and the gray image.
- **Rule.** An item counts for a model and task when the image changes its answer: right with the full image and
  wrong with the gray one, in E016's runs of that model. Right means a score ≥ 0.5: correct on the 0/1 metrics,
  and on TextVQA at least two of the ten annotators.
- **Reported, not deciding.** Every condition still runs on all items. Each gate's analysis repeats itself on the
  kept items (`filtered/*`, a section at the end of analysis.md). The rule lives in the analysis
  (`ITEM_FILTER_DEFAULTS`, overridable by `gate.item_filter`), so it can change without a rerun. No experiment's
  config changed, so runs already made on the server resume as before.
- **Kept items** (E016): Thinking 88 / 77 / 91 / 68 of 100 (RefCOCO / TextVQA / CountBench / ChartQA);
  Instruct 81 / 80 / 80 / 61; both models 75 / 70 / 78 / 49.
- **Bias.** On the kept items Full is right by construction, so a difference from Full also holds Full's own
  run-to-run luck. Contrasts between two pruned conditions do not carry it.
- **First readout** (G18, [E017's README](../experiments/E017-where-what-h1-split/README.md)): H1 holds on the
  kept items too (RefCOCO −34.1, TextVQA −2.3), and FastV − Random on RefCOCO is −11.4 [−21.6, −1.1].
