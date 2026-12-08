# Roadmap

_Last updated: 2026-12-08 · Target: ICML 2027 submission (late Jan 2027; confirm the exact date when the call is out)_

**Direction (2026-12-03, [decisions/0009](decisions/0009-drop-paging-focus-attention-and-dstp.md)):**
paging and inference optimisation are dropped. The paper asks two questions:
1. Does a thinking VLM's reasoning actually need the visual tokens, and when?
2. Is DSTP's decode-time detection robust?

All results so far are in [results.md](results.md); gate status is in
[experiments/gates.yaml](../experiments/gates.yaml).

A milestone is done when its gates are recorded in the ledger, not when its code exists. A failed gate is
a result and changes the plan.

Status legend: ☐ not started · ◐ in progress · ☑ done · ~ ran, not decided · ✗ dropped

## Done

- ☑ **Repo, harness and environment.** One `uv sync` gives the server's environment; 121 tests pass,
  including fake-CUDA tests for the GPU-only code paths.
- ☑ **Server tooling, 2026-12-08** ([decisions/0010](decisions/0010-ck-resumable-named-runs.md)): one command,
  `./ck`, with run folders that resume after a failure instead of starting over ([RUNNING.md](../RUNNING.md)).
- ☑ **G0, G1 (E000), 2026-11-15:** the premise holds. Image KV is 86 % of all KV at the end of a ScreenSpot-Pro trace.
- ~ **G3 (E003), 2026-11-16:** attention shifts during decoding, but only by 5–8 points of attention mass
  (the bar is 10). The six runs disagree. Not decided.
- ✗ **G5 (E005), round 0:** paging overhead was 0.60× of a decode step, against a limit of 0.15.
- ☑ **G11 (E010), 2026-11-27/28; recorded 2026-12-03:** MathVerse Vision Dominant needs the image.
  - FastV − blank = +15 points, exactly on the threshold.
  - FastV costs 15 points and DSTP 10.
  - Truncation is flagged: 12 of FastV's 18 lost items hit the token cap.
- ✗ **G12 (E011), 2026-11-27; recorded 2026-12-08:** `no_gap`. On synthetic chart pairs the full model is
  right on all 200 images after about 120 tokens of thinking, so pruning has nothing to hide: pair drop
  ≤ 2 points, collapse rise ≤ 1. FastV at DSTP's budget matches DSTP. Two repeats on 2026-12-07 agree.

## Next plan, in order

### A. Decide the framing after G12's `no_gap` ☐ (human; blocks all new GPU work)
- G12's pre-registered action: revisit the problem framing before more GPU time. G13 (E012) stays held:
  on ~120-token traces, masking from 25–75 % of the trace cannot say much about *when* evidence is needed.
- **Recommended:** move the timing question to MathVerse Vision Dominant, where G11 showed long traces
  (median about 3,000 tokens) and a 30-point image dependence. Hide the whole image from 0, 25, 50 or 75 %
  of the trace on. No region annotations needed; much of E012's masking code applies; cost about G11's
  (6–7 h). Pre-register as a new experiment, dry-run it here, then one `./ck run` on the server.
- **Alternatives:** harder chart pairs (no value labels, closer margins) and a new G12; or go straight to
  C and D below.
- The options with their trade-offs are in [results.md](results.md#open-decisions-human).

### B. Laptop: pre-register and test the chosen experiment ☐ (after A)
- New experiment folder, pre-registration, `./ck dryrun` on the tiny model, then one step in
  [SERVER_CHECKLIST.md](../SERVER_CHECKLIST.md).

### C. DSTP's detector (proposed E013) ☐ (pre-register after A)
- **C1, budget.** Does DSTP beat FastV at the same budget? On chart pairs, no: G12's `fastv-matched`
  matches DSTP. On MathVerse it is untested (G11 had no budget-matched condition).
- **C2, reaction to evidence removal.** In the step logs of an evidence-removal run (G13, or the timing
  experiment chosen in A), does DSTP's score cross its threshold soon after the evidence is hidden, more
  often than after a random region is hidden? This compares hits with false alarms. No such logs exist yet.
  - It needs a small script that summarises the `.gz` step logs on the server, because the logs are too big
    to send back.
- **C3, selectivity.** How often does the trigger fire on traces where nothing was removed?
  - G11 suggests it fires almost all the time: in 94–100 % of traces, with about 31 % (vd) and 73 % (vo)
    of steps inside a re-admission window.
  - Its per-item rate separates the items FastV damages (AUROC 0.65–0.77), but not its own errors.
- **Before reading any DSTP rows:** check our signal layer and head averaging against the earlier harness (Q17).

### D. Attention vs causal reliance per decoding step (G8/G9, E007) ☐ (after B; needs building)
- At sampled decoding steps, hide image areas from that step's query alone, then compare the effect on the
  next token (KL divergence) with the attention on those areas.
  - Does attention show what the step actually relies on?
  - Does the reliance persist late in the trace?
- **Building:** the per-step intervention probe, on the tiny model first. The probe and the gates are in
  [experiment_design_analysis.md](experiment_design_analysis.md).
- **Sample.** The original plan used ScreenSpot-Pro and MathVista. The chart pairs and MathVerse Vision
  Dominant are now in use, so choose when pre-registering.
- **Gate cost:** about 0.75 GPU-hours.

### E. Optional: how much of the pruning cost is truncation? ☐ (human decision)
- Rerun the G11 Vision Dominant items that hit the 8,192 cap, for full and FastV, at a higher cap
  (for example 16,384).
- This separates "pruning makes the trace run out" from "pruning makes the answer wrong" (Q20).

### F. Main tiers and paper ☐
- Main tiers only for the gates that pass in C and D, on the test split.
- Then the ARS pipeline (`paper/`), with provenance from `scripts/export_provenance.py`.

**What can happen now:** the server has nothing to run. Once A is decided, draft that pre-registration
first; C and D can be drafted alongside.

---

## Archive: paging milestones (dropped 2026-12-03)

Kept for the record. The code stays in the repo.

- **M0, scaffolding:** ☑ repo and research-log structure; ☑ review fixes and staged-gate design;
  ✗ third-party pins for Reroute, ShadowKV and kvpress.
- **M1, is the premise true?**
  - ☑ G0 and G1;
  - ☑ the gate dump;
  - ~ G3;
  - ✗ G2 (E001);
  - ✗ G5 (failed round 0; round 1 dropped);
  - ✗ G6 (E002).
- **M2, does paging work in simulation?** ✗ G4 (E004), ✗ G7 (E006 pilot), ✗ the main dump.
- **M3, main results:** ✗ E002 main, ✗ the paging baselines, ✗ E006 main.
- **M4, systems numbers and ablations:** ✗ real offload, ✗ serving port, ✗ ablations.
