# E016: Where vs what, G0: the floor and the trace lengths

- **Created:** 2026-12-17 · **Status:** ✓ G17 passed (2026-12-22, from decoded run 2026-12-21) · **Gate:** G17 (the plan's G0)
- **Design:** [research/where_vs_what_design.md](../../research/where_vs_what_design.md) · **Decision:** [0012](../../research/decisions/0012-where-vs-what.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tier:** gate only ([config.gate.yaml](config.gate.yaml)). On the server: `./ck smoke E016` (3 items of six Full conditions on the real models: do the answers parse?), then `./ck run E016`, then `./ck report E016`.

## Pre-registration (written 2026-12-17, before any run; do not edit afterwards)

**Question.** Does each of the four tasks need the image at all? How long are the thinking traces on them?

**Why.** The floor protects the later gates. A task that is solvable without the image cannot show a pruning
loss. The trace lengths replace the plan's ~800-token guess in the later gates' cost estimates.

**Runs** (16 conditions, `<model>-<dataset>-<method>`):
- models: `t` = Qwen3-VL-4B-Thinking, `i` = Qwen3-VL-4B-Instruct;
- datasets: refcoco (W1), textvqa (R1), countbench (W2), chartqa (R2);
- methods: `full`, and `blank` (No image: a grey image of the same size).

**Fixed protocol** (all five gates; [design](../../research/where_vs_what_design.md)):
- The same 100 seeded items per dataset in every condition. Greedy decoding, one seed. Thinking cap 8,192
  tokens; Instruct cap 512.
- Logged per item: output length, truncation (`hit_cap`), whether thinking finished (`think_closed`), whether
  an answer parsed, and the measured budget (`visible_visual_frac`).
- Stats: paired differences in points with bootstrap 95 % CIs, an exact sign/McNemar test, and Holm within the
  gate. The decision uses the point estimates, as the human's plan writes them.
- Thresholds are the human's (plan of 2026-12-17). They are not changed here.

**Decision rule (G17).**
- Keep a dataset only if Thinking's Full − No image ≥ **20 points**. Instruct's floor is reported.
- **Pass:** W1 and R1 are kept (G18 needs them). The W2 and R2 keep flags are read again by G19.
- Also reported: per-condition trace statistics, and estimated hours for G18–G21 from Full's measured seconds
  per item (4 at a time).

**On fail.** W1 or R1 below the floor: G18 cannot run as planned (human). If W2 fails, the plan's backup is
SpatialSense VQA (its loader is not built yet).

**Unlocks.** G18 (E017).

**Cost.** 16 conditions × 100 items. About 2–5 h with 4 jobs on the shared H100 (800 Thinking traces at about 20 tokens/s per job; Instruct answers are short).

## Runs

| Date | Conditions | Commit | Result |
|---|---|---|---|
| 2026-12-21 | 16 conditions (`{t,i}-{refcoco,textvqa,countbench,chartqa}-{full,blank}`, n=100 each) + `_smoke` + `analysis` | `2a042e0` (dirty) | `runs/E016-where-what-floor/analysis/analysis.md` |

## Results

From `runs/E016-where-what-floor/analysis/analysis.md` (n=100 per condition):

- **Thinking (Qwen3-VL-4B-Thinking):**
  - W1 `refcoco`: Full `88.0` vs Blank `0.0` → `+88.0` pts `[81.0, 94.0]` (tokens mean/median: `232 / 164` Full, `266 / 134` Blank; `9` s/item Full)
  - R1 `textvqa`: Full `77.0` vs Blank `3.3` → `+73.7` pts `[65.5, 81.4]` (tokens mean/median: `199 / 78` Full, `511 / 283` Blank; `12` s/item Full)
  - W2 `countbench`: Full `91.0` vs Blank `0.0` → `+91.0` pts `[85.0, 96.0]` (tokens mean/median: `374 / 98` Full, `67 / 60` Blank; `17` s/item Full)
  - R2 `chartqa`: Full `79.0` vs Blank `11.0` → `+68.0` pts `[59.0, 77.0]` (tokens mean/median: `340 / 141` Full, `694 / 479` Blank; `14` s/item Full)
- **Instruct (Qwen3-VL-4B-Instruct, control):**
  - W1 `refcoco`: `+80.0` pts (`87.0` vs `7.0`); R1 `textvqa`: `+78.5` pts (`84.4` vs `5.9`); W2 `countbench`: `+80.0` pts (`81.0` vs `1.0`); R2 `chartqa`: `+61.0` pts (`71.0` vs `10.0`).
- **Estimated wall time for later gates** (4 conditions at a time): G18 `0.3 h`, G19 `0.5 h`, G20 `0.7 h`, G21 `0.4 h`.

### Item-level filter (added 2026-12-22 at the human's request, after the results; it does not change G17)

The human's walkthrough on 2026-12-22 replaced the whole-task floor with a filter on items, applied at reporting
time from E016 on. An item counts for a model and dataset when the image changes its answer: right with the full
image (score ≥ 0.5) and wrong with the gray one, in this experiment's runs of that model.
- Every gate keeps running every condition on all items. Its analysis then also reports itself on the kept items
  (`filtered/*`), so the rule can change later without a rerun (code: `item_filter` in
  `src/cuekeep/eval/wherewhat_analysis.py`).
- Kept items, Thinking: RefCOCO 88, TextVQA 77, CountBench 91, ChartQA 68 (of 100). Instruct: 81, 80, 80, 61.
  Kept for both models: 75, 70, 78, 49. Table: [results/item_filter.md](results/item_filter.md).
- G17's pre-registered rule and its decision stand: all four tasks clear the 20-point floor. A task is no longer
  dropped as a whole. If a task fell below the floor, its kept items would still be reported.

## Gate decision

**G17 PASSED** (2026-12-22): all four Thinking datasets exceed the pre-registered `>= 20` point floor (W1, R1, W2, R2 kept). Unlocks G18 (`E017-where-what-h1-split`).

## Audit and exploratory follow-ups (2026-12-22, after the results; not pre-registered, they decide nothing)

The later gates read these Full runs as their baselines, so a scoring problem here would carry into G18 to G21.
Curated copies of all 16 runs, the server's analysis and the smoke rerun are in `results/` (`runs/` is not in git).

- **Scores and runs** (`python scripts/audit_wherewhat.py E016` → [results/audit.md](results/audit.md)). All 1,600
  items rescore to their stored scores from the raw outputs with the committed scorer. The only differences are 3
  stored answers cut at 300 characters, as the runner does by design. Every run is at `2a042e05` with local changes,
  one attempt, status ok. All conditions of a dataset ran the same 100 ids in the same order, with no masking.
  The server's `./ck analyze` reproduces on the laptop (18 of 18 summary values).
- **Every wrong Full answer was read by hand.** CountBench, TextVQA and RefCOCO misses are real errors (a wrong
  count, a misread word, a box on another object). On RefCOCO the gold boxes are consistent with the image sizes
  and with the token grid on every item.
- **ChartQA's metric also scores format.** 13 of Thinking's 21 Full misses are format only: `56.6%` for 56.6 (6
  items, which the official relaxed accuracy reads as 0.566), a parenthetical or list gold answered in short form
  (5), `U.S.` losing its final period to the answer extraction (1) and an unevaluated `62/29` (1). A format-lenient
  reading gives Thinking 92 instead of 79 and Instruct 73 instead of 71. All 7 year items score correct without the
  image, because relaxed accuracy accepts any year within 5 % (`1933` for 2001).
- **No image** ([results/exploratory.md](results/exploratory.md), A). Thinking mostly answers `none`, `0` or no box
  (RefCOCO: 10 answers parse). What still scores: yes/no by chance and years (ChartQA), answers the question
  suggests (`the beatles`), and for Instruct on RefCOCO near-whole-image boxes on large targets (4) or a box where
  the words point, as in "horse on right" (3).
- **Thinking against Instruct** (B), paired per item: RefCOCO `+1.0 [−6.0, +8.0]`, TextVQA `−7.4 [−13.3, −1.8]`,
  CountBench `+10.0 [+3.0, +17.0]`, ChartQA `+8.0 [−3.0, +19.0]` (format-lenient `+19.0 [+10.0, +27.0]`). The
  TextVQA gap is in the answers (misread or partly read text), not in the metric (C).
- **Reading.** G17 stands: the floor passes under either ChartQA reading. ChartQA needs care in G19 and G20 (R2):
  a pruned condition that changes how often the model writes `%` moves R2 without any change in reading, and the
  7 year items cannot show a loss. Gates keep the pre-registered metric. The lenient reading is reported beside
  it as a sensitivity check (research/open_questions.md, Q30).
