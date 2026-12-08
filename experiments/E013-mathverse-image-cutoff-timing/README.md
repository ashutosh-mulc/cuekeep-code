# E013: MathVerse image-cutoff timing

- **Created:** 2026-12-08 · **Status:** ☐ ready to run · **Gate:** G14 · **Resolves:** Q20 (with the loop check)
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

| Run dir | Condition | Date | Notes |
|---|---|---|---|
| | | | |

## Results

## Gate decision

## Conclusion
