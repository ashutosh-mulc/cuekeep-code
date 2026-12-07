# Open questions and risks

Each item names the experiment or action that resolves it. Close an item by striking it through and
linking the evidence.

**2026-12-03:** paging and inference optimisation are dropped ([decisions/0009](decisions/0009-drop-paging-focus-attention-and-dstp.md)).
Q1, Q2, Q5, Q7, Q9, Q10, Q11, Q12 and Q16 belong to that work and are parked, not answered.

| # | Question / risk | Severity | Resolved by | Status |
|---|---|---|---|---|
| Q1 | Does the log m pooled stand-in approximate attention well on *real* Qwen3-VL keys, given that RoPE spreads keys within a region? Pool pre- or post-RoPE? | High | E001 (gate G2, then main) | open |
| Q2 | Does the covariance correction track true region mass better than the plain pooled logit? What rank r is enough? | High | E001 main | open |
| Q3 | Do the regions a thinking trace needs actually shift over decoding (H2)? | High | E003 (gate G3, then main). A failed G3 redirects the project | partly answered 2026-12-03: six G3 runs give a gap of 0.04–0.08 (MathVista) and 0.05–0.105 (ScreenSpot-Pro) against ≥ 0.10, so the shift is modest, and the runs disagree ([results.md](results.md)). G3 not decided; paging dropped |
| ~~Q4~~ | ~~Can PCIe fetch latency be hidden with a 1-step lookahead at batch size 1?~~ Yes: waiting for fetches costs 1.7% of a decode step (E005 round 0, `runs/E005-paging-overhead-microbench/20261116-000009-gate`). The remaining cost is bookkeeping, not the copy | Medium | E005 | **closed 2026-11-15** |
| Q5 | Does degraded perception lengthen traces enough to cancel the per-token savings (the ViMoD effect)? | Medium | E006 pilot (G7) trace-growth criterion; total response time in every table | open |
| Q6 | Reroute license: can we copy its code, or only take inspiration? | Medium | Check the repo | open |
| Q7 | Does Vortex/SGLang support a Qwen3-VL decode path? | Low (optional) | 1-day smoke test | open |
| Q8 | Will ViMoD, VisionPulse or SparseVILA release code before reviews? | Medium | Re-check Jan 2027 | open |
| Q9 | The exact demand-score definition in the original design notes | Medium | Compare with the design session | open |
| Q10 | Is attention mass the right fetch priority? On synthetic keys, every score variant ranks regions by the oracle benefit of fetching only weakly (Spearman 0.2–0.57) | High | E001 `benefit/*` on real keys; E004 CueKeep vs oracle paging | open |
| Q11 | How many seeds does sampling decoding need for stable method comparisons? | Medium | E002 main seed variance | open |
| Q12 | Does per-head share normalisation beat raw-max aggregation on real heads? (It wins on a constructed loud-head case; no difference on synthetic data without loud text heads) | Medium | E001 `agg/*` on real keys | open |
| Q13 | Are the gate thresholds in `experiment_design.md` set at the right level? They were chosen before any data existed | Medium | Review after G1–G3; changes need the human and a note in decisions/0005 | open |
| ~~Q14~~ | ~~How should timing gates be judged on a shared GPU?~~ Decided 2026-11-24 (human): by a baseline measured in the same process, interleaved, compared as medians. G5 round 1 uses `gate.judge: in_process` | Medium | decisions/0006 | **closed 2026-11-24** |
| Q15 | Are thinking traces long on the *real* tasks? E000's long ScreenSpot-Pro traces came from a bare-instruction prompt (explanations, 0/20 clicks); MME traces are short (median 104) | High | The gate dump records trace lengths with the GUI-click prompt and on MathVista | open |
| Q16 | How far below the official scores does rule-based answer extraction land (official evaluations often use a judge model)? | Medium | E002 gate (G6): inspect `samples.jsonl` for answers marked wrong that are right | open |
| Q17 | Does our DSTP match the earlier harness's? The paper leaves the signal layer and head aggregation open; we read the signal at layer K-1 = 1, with heads averaged after the softmax. The earlier harness logged trigger scores at layers 1, 18 and 35 | High (G12's DSTP vs budget-matched FastV) | Compare with that harness's code or a few of its trigger traces, before reading G12's DSTP rows | open |
| Q18 | Which MathVerse version decides G11? On Vision Only, a blank image removes the question itself (the question and choices are drawn in the image), so "priors" is out of reach there. We decide on Vision Dominant and still run Vision Only | High (G11) | The human, before the run (decisions/0008) | open |
| Q19 | Can ChartQA's tables be used? GPL-3.0; the tables are only in the GitHub folder or the HF zip; the CSV layout is undocumented | Medium (G12 realism) | The human's clearance; then check `read_chartqa_tables` on real files | open |
| Q20 | Do greedy thinking traces loop until the 8,192 cap more under pruning? A longer output under FastV (DSTP's Table 4) would shift accuracy through truncation, not evidence | Medium | G11/G12 `hit_cap` and output length per condition | partly answered 2026-12-03 (G11): yes. FastV hits the cap on 26 % vs 17 % for full (vd); 12 of the 18 items FastV loses are cap hits. Where both finish, lengths are equal. Open: how much of the pruning cost is truncation (a higher-cap rerun; human) |
| Q21 | E002's rule-based scorer falls back to the whole text when `</think>` is missing, so a truncated multiple-choice trace can be scored on a stray letter in its thinking. The new gate scorers treat a missing `</think>` as no answer | Low (G6 truncation is < 5 % by design) | Decide before G6 runs whether E002 should do the same | open |
| Q22 | Local MPS runs in bf16 are wrong: torch 2.15's bf16 `is_causal=True` SDPA on MPS has relative error ≈ 1.7 (the boolean-mask path is right). The server's CUDA is unaffected | Medium (local checks only) | Use CPU or float32 for local model checks; `tests/gpu/test_conditions_accelerator.py` measures its floor on the mask path | open |
| Q23 | Is DSTP's detector selective? In G11 it fires in 94–100 % of traces, a median of 15 (vd) and 35 (vo) times per 1,000 tokens; on vo that is about 73 % of steps inside a re-admission window. Its per-item rate separates the items FastV damages (AUROC 0.65–0.77) but not its own errors (0.44–0.46) | High (the DSTP-robustness question) | G12 `fastv-matched` (budget vs trigger); a step-level test on G13's logs (RVIS around the onset of a key vs random mask), to be pre-registered | open |
| Q24 | E003's six gate runs used the same config and samples but disagree by up to 0.06; the dump was apparently re-captured between runs on the server | Medium (any attention analysis on dumps) | Pin and keep the dump (or record its digest) in future attention analyses | open |
