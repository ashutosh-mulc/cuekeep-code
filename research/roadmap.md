# Roadmap

_Last updated: 2026-12-24 (sections W and C2 only) · No deadline and no target venue since 2026-12-23 ([decisions/0018](decisions/0018-drop-acl-go-deeper-two-families.md))_

**Direction (2026-12-03, [decisions/0009](decisions/0009-drop-paging-focus-attention-and-dstp.md)):**
paging and inference optimisation are dropped. The paper asks two questions:
1. Does a thinking VLM's reasoning actually need the visual tokens, and when?
2. Is DSTP's decode-time detection robust?

**Narrowed (2026-12-17, [decisions/0012](decisions/0012-where-vs-what.md)):** the main line is now "where vs
what" under visual-token pruning: does FastV keep *what* but lose *where* in Qwen3-VL-4B-Thinking? Does
reasoning change it, and is it selection or budget? Gates G17–G21 (E016–E020), design in
[where_vs_what_design.md](where_vs_what_design.md). Next on the server: `./ck smoke E016`, `./ck run E016`.
C and C2 below (E014, E015) are on hold: the plan puts MathVerse and step-level masking out of scope until
its gates pass (human).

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

### A. Framing after G12's `no_gap` ☑ (decided by the human, 2026-12-08; [decisions/0011](decisions/0011-after-g12-timing-on-mathverse.md))
- The timing question moves to MathVerse Vision Dominant as a new gate, G14 (E013). Harder chart pairs are
  dropped. The DSTP-detector and per-step analyses (C, D) will use E013's logs. Q18 is confirmed: Vision
  Dominant decides.

### B. Server: G14 (E013), MathVerse image cutoff ☑ (ran 2026-12-08, 7.9 h; recorded 2026-12-14)
- **Problems:** the 83 that G11's full run finished.
- **Conditions,** all in one `./ck run E013`:
  - a full rerun with per-step logs;
  - the whole image hidden from 0, 25, 50 or 75 % of G11's trace on;
  - a FastV rerun with saved traces;
  - Vision Only from 0.
- **Verdict:** front-loaded, spread or intermediate.
- **Loop check** on every capped trace here and in G11 (Q20).
- **Forced close** (amendment 1, 2026-12-08): every capped trace is closed with Qwen's stop phrase and
  answered within 1,024 tokens. This is a secondary readout. `./ck smoke E013` checks it on the real model first.
- Pre-registered in [E013's README](../experiments/E013-mathverse-image-cutoff-timing/README.md); the dry run
  passes on the tiny model.
- **Result: G14 passed, verdict `spread`, but the noise flag is raised.**
  - Hiding the image from 0 changes 65 % of answers.
  - From 0.25 on, a mask changes no more answers than an unmasked rerun (13 %).
  - How to read it is the human's call: see results.md, Open decisions (options a–c), and Q25.

### W. "Where vs what" (E016–E020, gates G17–G21) ☑ (pre-registered 2026-12-17; all recorded by 2026-12-24)
- G17 (E016): the floor and the trace lengths. Full and No image, on four datasets × two models × 100 items.
- G18 (E017, H1): FastV vs Full on RefCOCO and TextVQA, with Random as a control.
- G19 (E018, H2): CountBenchQA and ChartQA, with the Instruct control.
- G20 (E019, H3): DivPrune and Downsample, on RefCOCO and TextVQA only since G19 failed (decision 0015).
  **Failed 2026-12-24, `budget`:** no method keeps both tasks. The direction is the human's (results.md, Open decisions).
- G24 (E023): rerun noise. **Passed 2026-12-24.**
- G21 (E020, H4): DSTP vs FastV at DSTP's measured budget. Not run (decision 0015).
- The outcome table in the design file says what each result means for the method; any method waits for these
  gates.

### C. DSTP's detector (E014, gate G15) ◐ (pre-registered 2026-12-15; on hold since 2026-12-17)
- **C1, budget.** Does DSTP beat FastV at the same budget? On chart pairs, no: G12's `fastv-matched`
  matches DSTP. On MathVerse it is untested (G11 had no budget-matched condition).
- **C2, reaction to evidence removal.** In E013's step logs, does DSTP's score cross its threshold soon after
  the image is hidden? It compares masked runs with the full rerun at the same steps: hits vs false alarms.
  - It needs a small script that summarises the `.gz` step logs on the server, because the logs are too big
    to send back.
- **C3, selectivity.** How often does the trigger fire on traces where nothing was removed?
  - G11 suggests it fires almost all the time: in 94–100 % of traces, with about 31 % (vd) and 73 % (vo)
    of steps inside a re-admission window.
  - Its per-item rate separates the items FastV damages (AUROC 0.65–0.77), but not its own errors.
- **Before reading any DSTP rows:** check our signal layer and head averaging against the earlier harness (Q17).
- **2026-12-15: E014 pre-registered (G15).** It tests C2 and reports C3, from E013's step logs, without new
  generation. Each masked trace is compared with itself before its mask step, against the unmasked rerun's own change
  at the same step (Q26).
  - Decided on DSTP's score at layer 1, unpruned: AUROC of masked vs unmasked changes; ≥ 0.70 with a positive CI is
    `reacts` (pass). Layers 18 and 35, the attention mass on the image and entropy are reported.
  - C1 is left out: at n = 83 with 13 % rerun noise, a 5-point accuracy difference cannot be resolved.
  - Server: `./ck run E014` where E013's condition folders and their `.gz` files are, then `./ck report E014`.

### C2. Image need by step and layer; where DSTP's repair comes from (E015, gate G16) ☑ (G16 failed 2026-12-22; DSTP rerun recorded 2026-12-24)
- Chosen after the step back ([stepback_2026-12-16.md](stepback_2026-12-16.md), options a + b), by the human.
- Teacher-forced passes over E013's 83 unmasked traces, on the GPU (about 1 h). There is no generation, so the rerun
  noise (Q25/Q26) does not enter.
  - **A:** the image hidden from decode step t on, in six layer sets. KL of the answer's next-token predictions
    vs hiding it from step 0.
  - **B:** DSTP replayed on the trace, split into trigger timing (vs random), budget (vs FastV at the same
    budget), and early vs late windows. Compared with a schedule: the whole image for N steps, then FastV.
- Pass unlocks a free-generation test of that schedule vs DSTP and FastV (main tier, not built).
- It covers most of D's question on MathVerse (KL of hiding the image per step, with the text fixed). D's
  region-level, attention-vs-reliance part remains.

### D. Attention vs causal reliance per decoding step (G8/G9, E007) ☐ (after B; needs building; partly covered by C2)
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

**What can happen now (2026-12-17):** one server round runs E014 (G15) and E015 (G16), thresholds approved (SERVER_CHECKLIST.md). Earlier: the human reads G14 (results.md, Open decisions). E014 (C) is ready for the server once the human has reviewed its thresholds; it needs no GPU. On the laptop, the pre-registrations for C and D can be drafted from E013's logs. 2026-12-15: greedy reruns on the server do not reproduce each other (Q26), so C and D should compare signals within a trace, before vs after its mask step, not across conditions at the same step.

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
