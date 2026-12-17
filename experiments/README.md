# Experiments

The plan is staged: small **gates** on fixed dev-split samples decide go / no-go, and each **main**
tier is held until its gates pass. The design, thresholds and on-fail actions are in
[research/experiment_design.md](../research/experiment_design.md) (paging, paused) and
[research/experiment_design_gates_v3.md](../research/experiment_design_gates_v3.md) (active: G11–G13); the live status is in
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
| [E014](E014-dstp-detector-under-image-removal/) | DSTP's detector under image removal (from E013's step logs; no generation) | G15 | — (gate only) | ☐ pre-registered; approved 2026-12-17; runs on the server's CPU where E013's logs are | — | 2026-12-15 |
| [E015](E015-image-need-by-step-and-layer/) | Image need by step and layer, and where DSTP's repair comes from (teacher-forced on E013's traces) | G16 | free-generation schedule test (not built) | ☐ pre-registered, Amendment 1, approved 2026-12-17; GPU where E013's token ids are | — | 2026-12-17 |
| [E016](E016-where-what-floor/) | Where vs what, G0: does each task need the image; trace lengths (RefCOCO, TextVQA, CountBenchQA, ChartQA; Thinking and Instruct) | G17 | — (gate only) | ☐ pre-registered 2026-12-17 (human's thresholds); ready for the server: `./ck smoke E016`, `./ck run E016` | — | 2026-12-17 |
| [E017](E017-where-what-h1-split/) | Where vs what, G1 (H1): FastV 25 % keeps what but loses where? (W1 RefCOCO, R1 TextVQA; Random control) | G18 | — (gate only) | ☐ pre-registered; held by G17 | — | 2026-12-17 |
| [E018](E018-where-what-h2-reasoning/) | Where vs what, G2 (H2): does the split survive reasoning (W2 CountBenchQA, R2 ChartQA); Instruct control | G19 | — (gate only) | ☐ pre-registered; held by G18 | — | 2026-12-17 |
| [E019](E019-where-what-h3-selection/) | Where vs what, G3 (H3): selection or budget? (DivPrune, Downsample at 25 %) | G20 | — (gate only) | ☐ pre-registered; held by G19 | — | 2026-12-17 |
| [E020](E020-where-what-h4-restoration/) | Where vs what, G4 (H4): does DSTP restoration fix where at a matched budget? | G21 | — (gate only) | ☐ pre-registered; held by G19 | — | 2026-12-17 |
<!-- index:end -->
