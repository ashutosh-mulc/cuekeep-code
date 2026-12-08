# 0011: After G12's `no_gap`, ask the timing question on MathVerse (E013, G14)

- **Date:** 2026-12-08
- **Status:** accepted (decided by the human)

## Context
G12 (E011) failed with `no_gap` (recorded 2026-12-08). On synthetic chart pairs the full model is right on
every image after about 120 thinking tokens, so pruning had nothing to hide. The pre-registered action was to
revisit the framing before more GPU time (human). G13 (E012) was designed for the same charts. There it would
mask from 25–75 % of a ~120-token trace, which says little about *when* evidence is needed.

## Options considered
1. **Timing on MathVerse Vision Dominant.** G11 already showed long traces (median about 3,000 tokens) and a
   real need for the image (a gray image costs 30 points). Hide the whole image from a fraction of the trace
   on. No region annotations are needed, and E012's masking applies.
2. **Harder chart pairs and a new G12.** This needs new pairs and a laptop check first, and the traces might
   stay short.
3. **Go straight to the DSTP-detector and per-step reliance analyses** (roadmap C and D).

## Decision
The human's decisions:
- **Option 1, as a new pre-registered gate:** E013, gate G14.
  - Conditions: a full rerun with E012's per-step logs at layers 1/18/35; the whole image hidden from
    f ∈ {0, 0.25, 0.5, 0.75} of G11's full output length, with prefill untouched; a FastV 33 % rerun with
    saved traces. G11's settings throughout.
  - Score: only the 83 problems on which G11's full trace finished. The primary metric is "answer changed vs
    full"; cap-hit rate and output length are reported per condition.
  - Decision rule: as E012. If f0 changes < 20 %, look at f0 on Vision Only before interpreting.
  - Loop check: the repeated-8-gram share in the last 1,000 tokens of every capped trace.
  - Save the full token ids and decoded text for every condition.
  - The pre-registration is in the README before any GPU run.
- **Option 2 is dropped.**
- **Option 3's analyses** will use E013's logs.
- **Q18 confirmed:** Vision Dominant is the deciding arm.
- **Everything runs in one step** (the human, later the same day: "we'll run wholly"). Every condition,
  including the FastV rerun and Vision Only f0, runs in one `./ck run E013`. Vision Only is read only when
  the rule asks for it.

Choices made by the agent, recorded in the pre-registration:
- **Reference.** "Answer changed" is measured against G11's full answer, as in E012. The full rerun measures
  run-to-run noise, which is flagged above 5 %.
- **Which problems run.** Only the 83 scored problems are run; the 17 capped ones are not.
- **Same answer.** Answers match if they are numeric and within 1 %, or the same string. A capped trace
  counts as changed.
- **Step logs** are kept in every condition, not only `full`, because the DSTP-detector analysis needs them
  under the masks.
- **The loop check** also covers G11's four Vision Dominant runs, whose token ids are on the server. The cutoff
  "loop if ≥ 50 % repeated" is descriptive.

## Consequences
- **G13 stays held.** The chart pairs stay in the repo but are not used further.
- **E013** reads G11's legacy run folders on the server (`source_runs`). A missing folder stops the run with a
  clear message. Missing token ids only skip the prefix check and that part of the loop check.
- **Supporting changes:**
  - The runner gained a whole-image region (`region: image`) and a probe option for the attention mass on
    the image (`probe.mass_on: image`).
  - `./ck report` can bring back chosen `.gz` files (`report.include_gz`; E013 sends the full texts).
  - E010 has a dry run on a fake MathVerse saved to disk, which E013's dry run builds on.
- **Revisit** if the full rerun's noise is too high to read the 5 % threshold (`gate/flag_noise`).
- **Amendment 1 (the human, 2026-12-08, before any run): forced close.**
  - Every trace that hits the 8,192 cap is closed with Qwen's stop phrase and answered within 1,024 more
    tokens, with the condition still active. This is a secondary readout; the primary metric and the rule
    are unchanged.
  - The new code: `force_close` in the runner, the `forced/*` analysis, and `./ck smoke E013`, which checks
    the forced close on the real model before the long run.
  - The details are in E013's README, "Amendment 1".
