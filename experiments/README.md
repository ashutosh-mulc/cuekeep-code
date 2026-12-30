# Experiments

The plan is staged: small **gates** on fixed dev-split samples decide go / no-go, and each **main**
tier is held until its gates pass. The design, thresholds and on-fail actions are in
[research/experiment_design.md](../research/experiment_design.md) (paging, paused) and
[research/experiment_design_gates_v3.md](../research/experiment_design_gates_v3.md) (G11–G13); [research/where_vs_what_design.md](../research/where_vs_what_design.md) (G17–G21); the live status is in
[gates.yaml](gates.yaml) (`python scripts/gate.py list`).

Each experiment is a folder `E###-slug/`, created with `python scripts/new_experiment.py "title"`:

| File | Role |
|---|---|
| `README.md` | **Pre-registered** question, hypothesis, and per tier: sample, pass criteria, on-fail action, what it unlocks. Written *before* running. Then the runs, results, gate decision and conclusion |
| `config.<tier>.yaml` | One config per tier (`gate`, `pilot`, `main`, `synthetic`). Sets `tier`, `requires_gates`, the sample, and the gate thresholds |
| `run.py` | `main(cfg, run)`: the experiment logic. It writes the gate verdict into the summary as `gate/*` |
| `provenance.yaml` | ARS `experiment_provenance[]` entry (planned vs executed, negative results, limitations) |
| `results/` | Curated outputs worth keeping in git. Raw runs stay in `runs/` (gitignored) |

```bash
python scripts/run.py experiments/E003-attention-shift/config.gate.yaml dump_path=<dir>   # refuses if a required gate has not passed
./ck run E011 --gpus 0        # conditions in runs/E011-.../<condition>/, resumable; the gate analysis at the end (RUNNING.md)
./ck analyze E011             # G11-G13 verdicts across the finished condition runs
python scripts/gate.py set G3 passed --evidence runs/E003-attention-shift/<ts>-gate --note "gap 0.14 on ScreenSpot-Pro"
```

Lifecycle: ☐ planned → ◐ running → ✓ supported / ✗ refuted / ~ inconclusive; — dropped (not run, by decision). Never delete a refuted
experiment or a failed gate; its `negative_results` feed the paper's limitations.

## Index

All results so far, with the numbers and caveats, are collected in [research/results.md](../research/results.md).

| ID | Title | Gate | Main tier held by | Status | Key result | Created |
|---|---|---|---|---|---|---|
| [E000](E000-env-smoke/) | Environment smoke test + premise census | G1 | — (gate only) | ✓ G1 passed | Visual KV is 86% of all KV at the end of a ~1k-token trace (ScreenSpot-Pro); prompt caveat | 2026-11-11 |
| [E001](E001-pooled-attention-fidelity/) | Pooled stand-in fidelity | G2 | G2 | — dropped (decisions/0009) | Synthetic code check only | 2026-11-11 |
| [E002](E002-full-kv-reference/) | Full-KV reference (MathVista-mini, ScreenSpot-Pro; in-repo harness) | G6 | G6 + cost approval | — dropped (decisions/0009) | — | 2026-11-11 |
| [E003](E003-attention-shift/) | Attention shift during decoding | G3 | G3 | ~ inconclusive; G3 not decided, paging dropped | Gap 0.044–0.079 (MathVista), 0.047–0.105 (ScreenSpot-Pro) vs ≥ 0.10 over 6 runs that disagree; 5 marginal, none passes | 2026-11-12 |
| [E004](E004-teacher-forced-paging-fidelity/) | Paging fidelity under teacher forcing | G4 | — (gate only) | — dropped (decisions/0009) | — | 2026-11-12 |
| [E005](E005-paging-overhead-microbench/) | Paging overhead microbenchmark | G5 | — (gate only) | ✗ round 0; round 1 dropped (decisions/0009) | Overhead 0.60× of a decode step (limit 0.15): per-layer host syncs; lookahead hides the copy | 2026-11-12 |
| [E006](E006-accuracy-memory-tradeoff/) | Accuracy vs visual-KV memory | G7 (pilot) | G3, G4, G6, G7 | — dropped (decisions/0009) | — | 2026-11-12 |
| [E010](E010-no-image-control/) | No-image control on MathVerse (plan gate 1) | G11 | — (gate only) | ✓ G11 passed (on the threshold; truncation flagged) | Vision Dominant: full 50, FastV 35, DSTP 40, blank 20; FastV − blank +15 [5, 25] | 2026-11-26 |
| [E011](E011-counterfactual-chart-pairs/) | Counterfactual chart pairs under pruning (plan gate 2) | G12 | — (gate only) | ✗ G12 failed (`no_gap`; full at ceiling), 2026-12-08 | — | 2026-11-26 |
| [E012](E012-evidence-mask-timing/) | Evidence-mask timing (plan gate 3) | G13 | — (gate only) | ☐ held: G12 failed; question moved to E013 (G14) | — | 2026-11-26 |
| [E013](E013-mathverse-image-cutoff-timing/) | MathVerse image-cutoff timing (when the reasoning needs the image) | G14 | — (gate only) | ✓ G14 passed: verdict `spread`, but inside rerun noise (13 %); image needed from the first decode step (65 % changed) | Hiding the image from 0 changes 65 % of answers; from 0.25 on, no more than an unmasked rerun | 2026-12-08 |
| [E014](E014-dstp-detector-under-image-removal/) | DSTP's detector under image removal (from E013's step logs; no generation) | G15 | — (gate only) | ✗ G15 failed (`no_reaction`), 2026-12-22 | DSTP's detection score does not react when the image is hidden mid-trace: AUROC 0.507 [0.485, 0.527]; the simulated trigger fires equally (82.4 %) with and without the image | 2026-12-15 |
| [E015](E015-image-need-by-step-and-layer/) | Image need by step and layer, and where DSTP's repair comes from (teacher-forced on E013's traces) | G16 | free-generation schedule test (not built) | ✗ G16 failed (A1 `late`), 2026-12-22 | Late steps still lose 0.52–0.68 of the never-seen effect when the image is hidden from t = 256–1024 (KL, teacher-forced); 54 % of all KL mass falls in the first 256 thinking steps. DSTP rerun as in the paper (2026-12-23): it removes 0.9 % [−2.0, 3.2] of FastV's KL departure, against 15.3 % for FastV at the same budget | 2026-12-17 |
| [E016](E016-where-what-floor/) | Where vs what, G0: does each task need the image; trace lengths (RefCOCO, TextVQA, CountBenchQA, ChartQA; Thinking and Instruct) | G17 | — (gate only) | ✓ G17 passed (2026-12-22) | All 4 Thinking datasets ≥ +68 pts over blank (RefCOCO +88, TextVQA +73.7, CountBench +91, ChartQA +68); all kept. Audit: all 1,600 scores reproduce; ChartQA's metric also scores format (Q30) | 2026-12-17 |
| [E017](E017-where-what-h1-split/) | Where vs what, G1 (H1): FastV 25 % keeps what but loses where? (W1 RefCOCO, R1 TextVQA; Random control) | G18 | — (gate only) | ✓ G18 passed (2026-12-22) | H1 holds: FastV 25 % − Full is −27.0 pts on W1 RefCOCO and +0.5 pts on R1 TextVQA (Random: −19.0 W1, −20.1 R1). Predicted mechanism failed: FastV keeps less of the object than random, and its losses go with that (exploratory) | 2026-12-17 |
| [E018](E018-where-what-h2-reasoning/) | Where vs what, G2 (H2): does the split survive reasoning (W2 CountBenchQA, R2 ChartQA); Instruct control | G19 | — (gate only) | ✗ G19 failed (`does_not_survive`), 2026-12-22 | FastV 25 % also loses counting (−41.0) and charts (−44.0) in Thinking, so the where/what split does not go beyond W1/R1; no rescue by reasoning; 28 % of ChartQA traces reach the cap, nearly all in loops | 2026-12-17 |
| [E019](E019-where-what-h3-selection/) | Where vs what, G3 (H3): selection or budget? (DivPrune, Downsample at 25 %; W1 and R1 only) | G20 | — (gate only) | ✗ G20 failed (`budget`), 2026-12-24 | No method keeps both tasks. RefCOCO / TextVQA: FastV 61.0 / 77.5, DivPrune 73.0 / 74.7, Downsample 80.0 / 68.9, Full 88.0 / 77.0. DivPrune missed by 2 items, so the verdict is not firm | 2026-12-17 |
| [E020](E020-where-what-h4-restoration/) | Where vs what, G4 (H4): does DSTP restoration fix where at a matched budget? | G21 | — (gate only) | ✗ not run (0015) | — | 2026-12-17 |
| [E021](E021-early-cutoff-detector-window-sweep/) | Early image cutoffs and the detector window (E014 follow-up) | G22 | — (gate only) | ✗ G22 failed (`flat`), 2026-12-25 | DSTP's score does not sense a missing image early either: AUROC 0.475 early, 0.498 late, while 33 points more answers change. Exploratory: removing the image at a median step of 223 costs 18 points | 2026-12-22 |
| [E022](E022-pruned-view-cutoff-timing/) | Image cutoff on a FastV-pruned view (ViMoD gap) | G23 | — (gate only) | ✗ not run (0015) | — | 2026-12-22 |
| [E023](E023-where-what-noise-floor/) | Where vs what: run-to-run noise floor (review F3) | G24 | — (gate only) | ✓ G24 passed (`above_noise`), 2026-12-24 | Every threshold of G17 to G20 is above rerun noise (bands 0 to 5.1 points). The noise sits in long traces; item sampling is the larger uncertainty | 2026-12-22 |
| [E024](E024-protect-the-opening-gate/) | Protect the opening: whole image for 256 steps, then FastV, in free generation (dev, first check) | G25 | E025, E026 | ✓ G25 passed (`go`), 2026-12-24 | At one visible budget, whole image for 256 steps then FastV beats even FastV: 69.0 vs 55.0, +14.0 [4, 24] (100 dev problems) | 2026-12-23 |
| [E025](E025-protect-the-opening-main/) | Protect the opening: main run, 300 fresh MathVerse problems, 16k cap, with FastV and DSTP | G26 | itself | ✓ G26 passed (`schedule_wins`), D1 `not_separated`, 2026-12-28 | Schedule 56.0 against 49.0 for FastV at its budget, +7.0 [2.3, 11.7] on 300 fresh problems (8,192 tokens). Against the unpruned-prompt control +4.7 [0.0, 9.7], not shown | 2026-12-23 |
| [E026](E026-second-model-8b/) | The main findings on Qwen3-VL-8B-Thinking (150 problems) | G27 | itself | ✓ G27 passed (`replicates`), 2026-12-25 | On the 8B: full 63.3, FastV 33 % 47.3, image hidden from the trace 28.7. Schedule 64.0 against 54.7 for FastV at its budget, on 150 fresh problems | 2026-12-23 |
| [E027](E027-position-ids-after-fastv-original-vs-renumbered/) | Position IDs after FastV pruning: original vs renumbered (finding study) | — (no gate) | — | ☐ pre-registered, built, not run | — | 2026-12-23 |
| [E028](E028-frozen-at-the-prompt-benchmark-or-model/) | Is grounding frozen at the prompt? Benchmark or model (Instruct and Thinking on MMStar and MathVerse) | G28 | itself | ☐ pre-registered, built, not run | — | 2026-12-25 |
| [E029](E029-visionpulse-reimplementation-check-on-chartqa/) | VisionPulse reimplementation check on ChartQA (against FastV and the full model) | G29 | itself | ☐ pre-registered, built, not run | — | 2026-12-26 |
| [E030](E030-per-step-selection-on-long-reasoning-traces/) | Per step selection against choosing once, at a matched budget, on long MathVerse traces | G30 | G29 + cost approval | ☐ pre-registered, built, not run | — | 2026-12-26 |
| [E031](E031-what-the-schedule-needs-after-the-opening/) | What the schedule needs after the opening: no image, or a smaller image throughout, against E025's runs (GLM reported) | G31 | itself | ☐ pre-registered, built, not run | none yet | 2026-12-26 |
| [E032](E032-prompt-or-opening-replay/) | Prompt or opening? What later reasoning inherits (exploratory replay of Qwen 4B and GLM-4.1V traces) | — (no gate) | — | ◐ Both Kaggle runs done (GLM not used, over the failure limit). Server version with Amendment 1 built, not run | — | 2026-12-26 |
| [E035](E035-toy-tests-of-sharp-questions/) | Toy tests of sharp questions (small networks with known truth, laptop) | — (no gate) | — | ✓ five rounds run, 2026-12-30 | Hiding the image costs exactly the look-ups that depend on an earlier answer (mentioning them does not help): 100, 50, 25 and 13 % survive against 100, 50, 25 and 12.5 predicted, four of four seeds. Seven other predictions were killed | 2026-12-29 |
| [E036](E036-named-or-dependent-look-ups-on-real-models/) | Which look-ups survive when the image is hidden from everything the model writes? Independent or dependent, mentioned or not (Qwen Thinking and GLM decide) | G36 | itself | ☐ built, not run | — | 2026-12-30 |
<!-- index:end -->
