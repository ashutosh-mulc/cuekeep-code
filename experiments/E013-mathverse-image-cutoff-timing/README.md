# E013: MathVerse image-cutoff timing

- **Created:** 2026-12-08 · **Status:** ✓ ran 2026-12-08, recorded 2026-12-14 (G14 passed; verdict `spread`, noise flag raised) · **Gate:** G14 · **Resolves:** Q20 (with the loop check)
- **Decision record:** [research/decisions/0011](../../research/decisions/0011-after-g12-timing-on-mathverse.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tiers:** gate only ([config.gate.yaml](config.gate.yaml)). Run: `./ck run E013`; analysis: `./ck analyze E013` (also run by `./ck run` at the end).

## Pre-registration (written 2026-12-08, before any run; do not edit afterwards)

**Background.** G12 (E011) failed with `no_gap`: on synthetic chart pairs the model answers after about 120
tokens, too short to ask *when* in a trace the image is needed. On 2026-12-08 the human moved the timing
question to MathVerse Vision Dominant, where G11 (E010) showed long traces (median about 3,000 tokens) and a
real need for the image (a gray image costs 30 points). G13 (E012) stays held. Vision Dominant is the deciding
arm (Q18, confirmed by the human on 2026-12-08).

**Question.** On MathVerse Vision Dominant, when does the reasoning need the image? If the image is hidden
from part-way through the trace, does the answer change?

**Hypothesis.** None stated; the decision rule separates the readings. Front-loaded: once the model has
read the image, it carries what it needs in the text. Spread: it keeps needing the image late in the
trace, which supports decode-time detection of evidence loss.

### Design

- **Items.** The 83 Vision Dominant problems on which G11's full run finished (did not hit the 8,192-token
  cap). Source run: `runs/E010-no-image-control/20261127-131231-vd-full`. The problems, their order, the
  prompt (`query_cot`) and the dataset settings are read from that run's `run_config.json`, so they are
  exactly G11's. The 17 problems whose G11 full trace hit the cap are not run.
- **Reference.** From the same G11 full run, per problem: the extracted answer, the output length T_ref, and
  the generated token ids (`tokens.jsonl.gz`, on the server). The token ids are used only for the prefix check.
- **Mask.** The whole image, i.e. every visual token of the image. From decode step t = floor(f × T_ref),
  f ∈ {0, 0.25, 0.5, 0.75}, the image's KV entries are hidden from every query in all layers. This is E012's
  masking (`RegionMask`), with the region set to the whole image.
  - **Prefill is untouched.** The prompt's text tokens (the question after the image) still read the image
    during prefill. f = 0 hides the image from every generated token.
  - Steps before t are not changed. They match the unmasked model bit for bit on the same hardware (tested).
- **Conditions,** with G11's settings: greedy decoding, seed 0, 8,192-token cap, default processor
  resolution, bf16, SDPA.
  - `full`: a rerun. It measures run-to-run noise against G11 and gives the per-step logs without a mask.
  - `img-f0`, `img-f25`, `img-f50`, `img-f75`.
  - `fastv33`: FastV, keep 0.333, K 2, as in G11, rerun with saved traces for the loop check. It is
    reported, not deciding.
  - `vo-img-f0`: f = 0 on Vision Only, on the 85 problems whose G11 Vision Only full trace finished (source
    run `runs/E010-no-image-control/20261127-202754-vo-full`). It is read only when the rule below asks for
    it, but it runs with the rest so that there is one server step.
  - In all, 6 × 83 + 85 = 583 generations, all in one `./ck run E013`.
- **Saved for every generation** (all conditions):
  - the full decoded text (`outputs.jsonl.gz`);
  - the generated token ids (`tokens.jsonl.gz`).
  - `results.jsonl` keeps the first 300 characters of the answer, as before. `./ck report E013` brings back
    the full texts; token ids and step logs stay on the server.
- **Per-step logs** (`steps.jsonl.gz`, every condition). At layers 1, 18 and 35:
  - DSTP's RVIS score (`rvis_cos`): the cosine to the prefill anchor's attention over the visual tokens,
    unpruned;
  - the attention mass on the image (`key_mass`), from unmasked logits;
  - the next-token entropy.

  The logs are not used by this gate. They are the input for the DSTP-detector and per-step reliance
  analyses (roadmap C and D).

### Metric

- **Answer changed.** The extracted answer differs from G11's full answer on the same problem.
  - **Same answer:** both are numeric and equal within 1 % relative (the scorer's tolerance), or they are
    equal as normalised strings (option letters for multiple choice).
  - **A trace that hits the cap counts as changed,** because it no longer gives full's answer.
- **Reported per condition:**
  - the change rate, with a Wilson 95 % CI;
  - the change rate among traces that did not hit the cap;
  - the share of traces whose tokens before t match G11's trace (prefix intact; for `full`, the whole
    trace), and the change rate among those;
  - accuracy;
  - the cap-hit rate;
  - mean and median output length;
  - the share of traces that reached step t (mask reached).

### Decision rule (computed by `./ck analyze E013` into `gate/*`; Vision Dominant; "late" means from 0.5)

| Outcome | `gate/verdict` | Action |
|---|---|---|
| From 0 > 20 % and from 0.5 < 5 % | `front_loaded` | Dependence is front-loaded (human: what it means for the direction) |
| From 0.5 > 10 % | `spread` | Dependence is spread over the trace: supports decode-time detection |
| Otherwise | `intermediate` | Report it (human) |

- **From 0 < 20 %** (`gate/needs_vo_f0`): read the `vo-img-f0` result before interpreting the verdict.
  If hiding the image from the first generated token changes so few answers, prefill may already have
  carried the image into the question's tokens. Vision Only puts the question itself in the image.
- **What `gate/pass` means.** True when the Vision Dominant result can be read on its own (from 0 ≥ 20 %).
  When it is false, the human interprets the result together with `vo-img-f0` before the ledger is set.
  The direction itself is the human's call in every case.
- **Noise (reported, not deciding).**
  - `gate/full_rerun_changed_rate` is the share of G11's answers that the full rerun changes.
    `gate/flag_noise` is raised above 5 %. Then the 5 % threshold is inside run-to-run noise, which the human
    weighs.
  - Why this matters: G12's repeats differed in trace length on 2–18 % of items. On 3,000-token traces, more
    answers may flip between identical runs.
- **Sample size (noted before data).** With n = 83, 5 % is about 4 problems, 10 % about 8 and 20 % about 17.
  The verdict is printed with the CIs.

### Loop check (after the run; reported, not deciding)

- **Which traces:** every trace that hit the 8,192 cap.
  - In this experiment's runs, including the `fastv33` rerun.
  - In G11's four Vision Dominant runs on all 100 problems: full, fastv33, dstp and blank, whose token ids
    are on the server. If they are missing there, the report says so and the check uses this experiment's
    runs only.
- **Measure:** the share of repeated 8-grams in the last 1,000 generated tokens. Of the 993 8-grams that start
  in that window, this is the share that repeat an 8-gram seen earlier in the window.
- **Label:** "loop" if the share is ≥ 0.5, otherwise "ongoing reasoning". This cutoff is descriptive and
  fixed before data. A trace cycling with period p scores about 1 − p/993; varied text scores near 0.
- **Reference:** the same measure on the last 1,000 tokens of finished traces that are at least that long,
  in the same runs.
- **Reported per run:**
  - the number of capped traces and of loops;
  - the median share, capped and finished;
  - in `analysis/loops.jsonl`, every capped trace with its share and the last 300 characters of its text.
- **Purpose:** this answers how much of G11's FastV loss is runaway loops rather than unfinished reasoning (Q20).

### Unlocks

- The direction decision (human): which of the paper's two questions the results lean on.
- The step logs feed the DSTP-detector analysis (roadmap C) and the per-step reliance analysis (D). Those
  are designed after this gate, from logs that already exist.

### Cost (estimate)

- **Tokens.** 583 generations. G11's full traces on these problems average 2,876 tokens. FastV and the masked
  traces may run longer or hit the cap more often, so the total is about 1.7–2.1 M tokens.
- **Time.** G11 decoded about 250 k tokens per hour with 4 jobs, which gives about 7–9 h wall-clock. The
  per-step probe adds a little.

## Amendment 1 (2026-12-08, before any run): forced close of capped traces

Decided by the human on 2026-12-08, before any E013 run. The pre-registration above is unchanged; this section
adds a secondary readout.

1. **The primary result is unchanged.** These stay exactly as above:
   - the 8,192-token cap;
   - the metric: "answer changed", where a capped trace counts as changed;
   - the decision rule.

   `gate/*` is computed as before, and it alone decides.
2. **Forced close.** This applies to every trace that does not finish within 8,192 tokens, in every condition.
   - **Still inside thinking** (no `</think>`): append Qwen's stop phrase, "Considering the limited time by
     the user, I have to give the solution based on the thinking directly now.", then `"\n</think>\n\n"`.
     The phrase goes directly after the last generated token. Then generate the answer with a separate
     budget of 1,024 tokens.
   - **Thinking closed but the answer cut:** continue the answer for up to 1,024 tokens.
   - **The condition stays active.** The image mask stays on and FastV pruning stays on. Decoding is greedy,
     as before.
   - **How it is done.** The prompt, the capped trace and the appended text are prefilled again under a
     fresh copy of the condition's mask. Then the answer is generated. On the tiny model this gives exactly
     the tokens an uninterrupted run gives (tested for full, FastV and the image mask). On the GPU, bf16
     prefill and step-by-step decoding can differ in the last bits. Step logs are not recorded for this part.
3. **Saved separately,** in `results.jsonl`:
   - `forced` (bool), `forced_answer`, `forced_tokens`, `forced_correct`;
   - also `forced_mode` (thinking or answer), `forced_parsed`, `forced_hit_budget`,
     `forced_appended_tokens` and `forced_wall_clock_s`.

   `outputs.jsonl.gz` gains `forced_text`, and `tokens.jsonl.gz` gains `forced_ids`. The existing fields
   are unchanged. On a trace that finished, `forced` is false and the other forced fields are empty.
4. **Reported per condition** (in `analysis.md`; keys `forced/*`; secondary, not deciding):
   - the 2×2 against G11's full answer: finished-same, finished-changed, forced-same, forced-changed;
   - the share of forced answers that are parsed, that hit the 1,024 budget, and that are correct;
   - the decision rule recomputed on the forced answers (`forced/verdict`). Here a capped trace counts as
     changed only if its forced answer differs from full's.
5. **Pre-registered reading.**
   - **Spread, but forced front-loaded.** If the primary verdict is `spread` but the forced verdict is
     `front_loaded`, late dependence shows as failure to conclude, not as a changed answer
     (`forced/reading`).
   - **FastV (Q20).** Report the share of `fastv33`'s capped traces whose forced answer is correct, together
     with the loop label. The loop-check section gives this per run and per label.
   - **A lower bound.** A forced answer comes from a trace that had not chosen to stop, so its accuracy is a
     lower bound. It is compared with full's answer.
   - **The higher cap is separate.** A 16,384-token cap stays the separate truncation rerun (roadmap E). It
     is not part of E013.
6. **Check on the real model before the run.**
   - **Why a separate check.** The laptop cannot run Qwen3-VL-4B-Thinking, and the dry run's tiny random
     model only checks the mechanics.
   - **What it runs.** On the server, `./ck smoke E013` runs `img-f0` and `fastv33` on the first 3 problems
     with a 768-token cap, so every trace is cut while thinking and closed as above. In G11, full, FastV
     and the gray image all ran longer than 768 tokens on these problems. It takes about 10 minutes.
   - **When it passes.** Every forced answer must be parsed by the scorer and must end within the 1,024-token
     budget. If not, the long run does not start, and the human decides.
   - **Not gate data.** Its runs go to `runs/E013-.../_smoke/` and come back with `./ck report E013`.
   - **If answers are unparseable in the real run anyway,** the forced close can be redone from the saved
     token ids without regenerating the traces. The primary result is unaffected.
7. **Cost.** Each capped trace adds one prefill of up to about 9 k tokens and at most 1,024 generated
   tokens. If 10–20 % of the 583 traces hit the cap, that is at most about 0.1 M more generated tokens,
   a few percent of the run.

## Amendment 2 (2026-12-08, before any run): software versions

- **What changed.** On 2026-12-08 the human moved the server from torch 2.15.0+cu132 to torch 2.11.0+cu130,
  because the server could not run the newer build. torchvision moves to 0.26.0, the version that pairs with
  torch 2.11.0. transformers stays at 5.23.0.
- **The reference ran on the old version.** G11 ran on 2.15.0+cu132, and its answers and traces are E013's
  reference.
- **The design, the metric and the rule are unchanged.** Two readouts mean something slightly different now:
  - **The full rerun.** `gate/full_rerun_changed_rate` now measures run-to-run noise and the version change
    together. It is the number that shows whether the version change matters. The 5 % flag applies as before.
  - **The prefix check.** A trace's tokens before step t will match G11's trace less often, because bf16
    arithmetic differs between builds. So the change rate among intact prefixes covers fewer problems.
- **Checked here.** The tests and the dry runs pass with torch 2.11.0 on the laptop (CPU).

## Runs

All seven conditions ran in one `./ck run E013` on 2026-12-08, 14:01–21:54 (7.9 h), on one H100 with torch
2.11.0+cu130 and transformers 5.23.0. Commit `4f99348`, with local server changes (`git_dirty`); the config
matches the repo's. Each condition finished in its first attempt. The folders are
`runs/E013-mathverse-image-cutoff-timing/<condition>/`; curated copies are in [results/](results/).

| Run dir | Condition | Date | Notes |
|---|---|---|---|
| `full` | full rerun | 2026-12-08 | **Counted.** 83 problems, 3.0 h |
| `img-f0` | image hidden from 0 | 2026-12-08 | **Counted.** 83, 5.9 h |
| `img-f25` | from 0.25 | 2026-12-08 | **Counted.** 83, 4.2 h |
| `img-f50` | from 0.5 | 2026-12-08 | **Counted.** 83, 3.9 h |
| `img-f75` | from 0.75 | 2026-12-08 | **Counted.** 83, 3.5 h |
| `vo-img-f0` | Vision Only, from 0 | 2026-12-08 | **Counted.** 85, 3.9 h |
| `fastv33` | FastV, keep 0.333 | 2026-12-08 | **Counted.** 83, 3.7 h |
| `analysis` | G14 analysis and loop check | 2026-12-08 | **Counted.** `gate/verdict: spread` |

**What came back** (an `encode_dir.sh` archive of the run folder, decoded 2026-12-14):
- **Included:** results, summaries, meta and logs of every condition, and the analysis's `summary.json` and
  `loops.jsonl`.
- **Not included:**
  - each condition's `config.yaml` and `run_config.json`, so `./ck analyze` cannot find the runs on the laptop;
  - the analysis's `analysis.md`;
  - the `.gz` files;
  - a `./ck smoke` folder.

**Checking the analysis.** [results/analysis.md](results/analysis.md) was recomputed on the laptop with the
same code. It matches the server's `summary.json` on all 125 values outside the loop check. The loop check
needs the token ids, which stay on the server, so its numbers are the server's. (2026-12-15: recomputed from
the texts as well; identical, see below.)

**2026-12-15: `./ck report E013`** (written on the workstation `ws2030077354` on 2026-12-14 at 21:54, pasted in
three parts and merged here):
- **What is new:** each condition's `outputs.jsonl.gz` (the full texts, as `report.include_gz` asks), now in
  [results/](results/). The other 42 files are byte for byte the ones decoded on 2026-12-14.
- **Still missing:** `run_config.json` and `config.yaml` in the condition folders.
  - `./ck report` packs every file it finds, so they are missing from the workstation's copy of the runs.
  - The runs were made on the job host (`run209323-e013-g14`, under `/group-volume/...`), where the analysis
    found them on 2026-12-08.
- **No `_smoke` folder in the copy either.** Whether `./ck smoke` ran is still unknown; it no longer matters,
  because the forced answers of the real run parsed.
- **The workstation checkout:** commit `4f99348`, empty `git diff`, and only the untracked `output.txt`.
- **Checks on the texts:**
  - Re-scoring the 583 traces and 61 forced answers reproduces every extracted answer and correctness flag in
    `results.jsonl`.
  - Retokenizing the texts and rerunning the loop check reproduces the server's 61 E013 labels and shares
    exactly.
  - Prompt and image token counts agree across conditions on every problem.

## Results

**Pre-registered readout** (Vision Dominant, n = 83; "changed" = the answer differs from G11's full answer,
and a capped trace counts as changed):

| Condition | Changed % [95% CI] | Changed, not capped % | Accuracy % | Hit cap % | Median tokens |
|---|---|---|---|---|---|
| full (rerun) | 13.3 [7.6, 22.2] | 8.9 | 56.6 | 4.8 | 2,356 |
| image hidden from 0 | 65.1 [54.3, 74.4] | 56.1 | 28.9 | 20.5 | 3,311 |
| from 0.25 | 15.7 [9.4, 25.0] | 6.7 | 49.4 | 9.6 | 2,281 |
| from 0.5 | 14.5 [8.5, 23.6] | 6.6 | 53.0 | 8.4 | 2,309 |
| from 0.75 | 13.3 [7.6, 22.2] | 5.3 | 55.4 | 8.4 | 2,531 |
| fastv33 | 43.4 [33.2, 54.1] | 34.7 | 37.3 | 13.3 | 2,599 |
| Vision Only, from 0 (n = 85) | 88.2 [79.7, 93.5] | 87.2 | 11.8 | 8.2 | 3,658 |

- **Verdict:** `spread`, because from 0.5 is 14.5 % (> 10 %). From 0 is 65.1 % (> 20 %).
- **`gate/pass` is true:** from 0 ≥ 20 %, so Vision Dominant can be read on its own (`gate/needs_vo_f0` false).
- **`gate/flag_noise` is raised.** The full rerun changes 13.3 % of G11's answers, above 5 %. The
  pre-registration says the human weighs this.
- **The full rerun's change rate is as high as the late masks'.**
  - From 0.75 changes exactly as many answers as the unmasked rerun (13.3 %).
  - From 0.5 and from 0.25 change one and two problems more (14.5 %, 15.7 %).
- **The prefix check barely applies.** Only 2.4 % of the full rerun's traces match G11's token for token
  (Amendment 2: G11 ran on torch 2.15.0+cu132; 2026-12-15: traces also diverge within one environment, see D
  below).
  - Few traces keep G11's tokens up to the mask's start: 16 problems for from 0.25, 7 for from 0.5, and 1
    for from 0.75.
  - None of these traces changed its answer.
- **Hiding the image from the first generated token is costly.** It changes 65 % of answers and halves
  accuracy (57 → 29 %). On Vision Only, where the question is in the image, it changes 88 %.

**Secondary readout: forced close** (Amendment 1; not deciding). See the full table in
[results/analysis.md](results/analysis.md).
- **Every capped trace was closed and answered.**
  - The scorer parsed every forced answer except one: a FastV multiple-choice trace that used the whole
    1,024-token budget without giving a letter.
  - About a third of forced answers ran to the budget (17 of 61).
- **Change rate with forced answers counted:**
  - full rerun 9.6 %;
  - from 0: 56.6 %; from 0.25: 9.6 %; from 0.5: 8.4 %; from 0.75: 7.2 %;
  - fastv33: 39.8 %.
- **The rule on forced answers gives `intermediate`** (from 0: 56.6 %, from 0.5: 8.4 %). The pre-registered
  reading (primary `spread`, forced `front_loaded`) does not apply.
- **The late masks again match the rerun.** On this readout too, the late masks change no more than the full
  rerun (9.6 %).

**Loop check** (reported, not deciding; the server's numbers):

| Run | Capped | Loops (share ≥ 0.5) | Median share, capped | Forced answer right |
|---|---|---|---|---|
| G11 full | 17 | 5 | 0.13 | — |
| G11 fastv33 | 26 | 9 | 0.14 | — |
| G11 dstp | 19 | 6 | 0.30 | — |
| G11 blank (gray image) | 14 | 5 | 0.45 | — |
| E013 full | 4 | 1 | 0.11 | 2 of 4 |
| E013 image hidden from 0 | 17 | 10 | 0.53 | 6 of 17 |
| E013 fastv33 | 11 | 2 | 0.12 | 3 of 11 (ongoing 2/9, loops 1/2) |

- **Q20: most capped FastV traces are unfinished reasoning, not loops.** In G11, 17 of FastV's 26 capped
  traces are below the loop cut, and their median share (0.14) is close to full's (0.13).
- **Loops come with losing the image.** They are most common when the image is gone from decoding: hidden
  from 0, 10 of 17; G11's gray image, median share 0.45.
- **Forced answers on FastV's capped traces** are right on 3 of 11, so most of those problems stay lost.
- **Reference.** Finished traces have a median share of 0.06–0.07 in every run.

**Exploratory follow-ups** (decided 2026-12-14, after seeing the results; not pre-registered; they decide
nothing). These pair each condition with E013's full rerun on the same problems. Script:
[exploratory.py](exploratory.py); output: [results/exploratory.md](results/exploratory.md).

| Condition | Changed vs G11: only here / only in rerun (McNemar p) | Accuracy: rerun right & this wrong / reverse (p) |
|---|---|---|
| from 0 | 44 / 1 (p ≈ 3e-12) | 24 / 1 (p ≈ 2e-6) |
| from 0.25 | 8 / 6 (p = 0.79) | 7 / 1 (p = 0.07) |
| from 0.5 | 6 / 5 (p = 1) | 5 / 2 (p = 0.45) |
| from 0.75 | 3 / 3 (p = 1) | 2 / 1 (p = 1) |
| fastv33 | 29 / 4 (p ≈ 1e-5) | 19 / 3 (p ≈ 9e-4) |

- **Paired with the rerun:**
  - The late masks change about as many answers as the unmasked rerun does, and not the same ones.
  - Hiding the image from 0, and FastV, change far more.
- **Accuracy falls step by step as the mask starts earlier:** 56.6 (rerun) → 55.4 → 53.0 → 49.4 → 28.9 %.
  After 0.25 the losses are 1–6 problems, and none is significant at n = 83.
- **Against E013's own full rerun,** the change rates are from 0.25: 21.7 %, from 0.5: 18.1 %, from 0.75:
  12.0 %. There is no same-environment noise floor (only one rerun), so these cannot be read on their own.
  (2026-12-15: D shows that the floor is not zero.)

**D. Same-environment reproducibility** (added 2026-12-15, when the texts arrived; exploratory, decides
nothing). Before its mask step t, a late-mask condition runs exactly the code of `full`, on the same inputs,
greedily. The mask hides nothing yet, so every attention call goes to the model's own kernel; on the laptop that
path is bit-exact (tested). Two such runs should therefore produce the same tokens up to the earlier mask step.

| Pair | Split before the earlier mask step | … at least 20 tokens before it | Median split step | Median mask step |
|---|---|---|---|---|
| full vs from 0.25 | 64 of 83 (77 %) | 64 (77 %) | 196 | 558 |
| full vs from 0.5 | 76 (92 %) | 75 (90 %) | 186 | 1,116 |
| full vs from 0.75 | 82 (99 %) | 81 (98 %) | 199 | 1,674 |
| from 0.25 vs from 0.5 | 67 (81 %) | 66 (80 %) | 178 | 558 |
| from 0.25 vs from 0.75 | 69 (83 %) | 68 (82 %) | 183 | 558 |
| from 0.5 vs from 0.75 | 77 (93 %) | 77 (93 %) | 185 | 1,116 |

- **Greedy decoding did not reproduce itself on the server.**
  - Nearly every trace split from its twin before any mask fired, typically about 190 tokens in.
  - The splits fall at near-ties, e.g. "The problem says" vs "The problem states".
  - The split steps come from retokenized texts. (Corrected 2026-12-15 after a code review: this said they are
    "exact to within a token", which retokenizing does not guarantee.) Two checks back them instead: all 332
    retokenized traces have the generated length (less the end token a finished trace drops), and requiring a
    split to fall at least 20 tokens before the mask step changes each count by at most one (third column).
- **So the late-mask conditions are mostly reruns plus a mask.** Their traces already differ from `full`
  before the image is hidden, so their change rates mix run-to-run noise with any effect of the mask.
- **The 13.3 % rerun noise is not mainly the torch change.**
  - A second rerun on torch 2.11 would not reproduce the first one either.
  - Once two traces have split, how often they end at different answers is the floor that every "answer
    changed" rate here sits on, whatever caused the split.
- **The design's "bit for bit" holds for the mask, not across runs.**
  - The pre-registration says steps before t match the unmasked model bit for bit on the same hardware.
  - The test behind that compares masked and unmasked generation in one process, on the laptop's CPU, with
    the tiny model. Across separate processes on the server, identical computations do not reproduce.
  - The provenance already listed this as a limitation ("not bit-reproducible across runs"); D measures it.
- **The cause is unknown.**
  - Four conditions shared one H100 (`jobs: 4`, as in G11), and no deterministic-algorithm settings were used.
  - Whether one job per GPU or `torch.use_deterministic_algorithms` restores reproducibility is untested
    ([Q26](../../research/open_questions.md)).
- **Pure reruns give too little to set a floor.** Late masks that never fired are pure reruns of `full`
  (17 runs on 14 problems, all short traces). One answer differs, and only because `full` hit the cap.

**Code review, 2026-12-15** (after the results; nothing above changes).
- **"Same answer" is absolute below 1.** The pre-registration and `numeric_rel_tol` say "within 1 % relative";
  the code (here and in the scorer) uses |a − b| ≤ 0.01 × max(1, |G11's answer|), so below 1 the tolerance is
  0.01 absolute. In E013 no answer pair judged "same" differs by more than 1 % relative, and no answer is scored
  correct only because of the absolute part. The docstrings now say what the code does; the code is unchanged.
- **The scorer could read a lower-case word as an option letter** ("the answer is a …"), and could stop a run
  on answers like "3/0". Both are fixed. Rescoring all 644 E013 answers from the texts with the fixed scorer
  changes none, and no stored multiple-choice answer in E010 or E013 is a lower-case letter.

## Gate decision

**G14: passed** (recorded 2026-12-14 with `scripts/gate.py`), from `gate/pass: true`. As pre-registered, this
means that the Vision Dominant result can be read without Vision Only.
- **The verdict is `spread`.**
- **The noise flag is raised:** the unmasked rerun changes 13.3 % of G11's answers. Both thresholds, 5 % and
  10 %, are inside that noise. Paired with the rerun, the late masks are indistinguishable from it.
- **The human weighs it.** As pre-registered, the human weighs the noise flag and decides what the result
  means for the direction.

## Conclusion

- **Supported:**
  - The model needs the image during decoding, not only at prefill. Hiding it from the first generated token
    changes 65 % of answers and halves accuracy, although the question's text tokens read the image during
    prefill.
  - FastV 33 % changes 43 % of answers.
- **Not resolved:** whether the reasoning still needs the image after the first quarter of the trace.
  - On the pre-registered metric, hiding it from 0.25, 0.5 or 0.75 changes no more answers than rerunning the
    unmasked model. The noise is about 13 %. (Corrected 2026-12-15: on 2026-12-14 this said "largely from the
    torch change". The texts show that traces also diverge within one environment, so the torch change is not
    needed to explain it; see D.)
  - Accuracy falls a little as the mask starts earlier, but within noise at n = 83.
  - The rule's `spread` comes from that noise. It is not evidence of late dependence.
- **Truncation (Q20):** most of FastV's capped traces are unfinished reasoning, not loops. Loops are common
  when the image is gone from decoding.
- **The step logs** (DSTP score, image attention mass, entropy at layers 1/18/35, every condition) are on the
  server for roadmap C and D.
