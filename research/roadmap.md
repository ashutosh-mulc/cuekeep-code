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

## Next plan, in order

### A. Server: G12, then G13 ☐ (about 7 h; [SERVER_CHECKLIST.md](../SERVER_CHECKLIST.md))
- **G12 (E011), chart pairs.** When accuracy looks fine, does pruning still miss an edit that flips the
  answer? Conditions: full, FastV 33 %, DSTP, and FastV at DSTP's budget.
- **G13 (E012), only if G12 passes.** If the key evidence is hidden from 0, 25, 50 or 75 % of the trace
  on, does the answer change? It also logs DSTP's detection score, the attention on the key region and
  the entropy at every step.

### B. Laptop: record G12 and G13 ☐ (as soon as the report arrives)
- Decode the report, then record the gates in the ledger, `results.md`, the READMEs, provenance and the notebook.
- **Decision points (human):**
  - G12 `no_gap`: pruning does not hide failures on chart pairs. Revisit the framing before spending more GPU time.
  - G13 `mapping_or_task_wrong`: draw the key-region mapping on 3 items, fix it, and rerun G13.
  - G13 `front_loaded`: the model takes in the evidence early and carries it in the text. Detection at
    decoding time then has less to do, and the paper leans on question 1.
  - G13 `spread`: the evidence is needed throughout the trace. That supports decode-time detection, and
    with it question 2.

### C. DSTP's detector (proposed E013) ☐ (pre-register after B; mostly analysis of logs that already exist)
- **C1, budget.** Does DSTP beat FastV at the same budget? This is G12's `fastv-matched`; it needs no new
  runs.
- **C2, reaction to evidence removal.** In G13's step logs, does DSTP's score cross its threshold soon
  after the key region is hidden, more often than after a random region is hidden? This compares hits with
  false alarms.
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

**What can happen now, while the server runs A:** draft the pre-registrations for C and D on the laptop.
Hold the building of D's probe until B has set the direction.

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
