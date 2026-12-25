# Pending decisions (the human's queue)

**One open item (2026-12-24), P10:** G20 failed as `budget`. Which direction follows? Recommendation: a coarse view of the
whole image plus fine detail on demand, first as a small gate on two model families, against Downsample and FastV at the
same budget. Read arXiv 2510.07143 before designing it. Evidence: [results.md](results.md), E019.

**The rest is decided.** The human delegated every item below to the agent on 2026-12-22. The outcomes and reasons are in
[decisions/0015](decisions/0015-queue-decided-2026-12-22.md), and any of them can be reversed. The table is kept as it
stood. P9 decides E019 and E020.

| # | Decision | Recommendation |
|---|---|---|
| P1 | ~~Which scorer decides G19?~~ Moot: G19 gave the same verdict under v1 and v2 (2026-12-22). | Nothing to decide. |
| P2 | E019 has no DivPrune arm that prunes before the LLM (F4). Add `*-divprune-k0` conditions (`k_layer: 0`) to E019 before it runs? | Yes, as an amendment, if E019 has not started on the server. |
| P3 | G11 passed on FastV − blank (+15.0), which also shrinks when FastV damages the model (F2). Cite MathVerse's need for the image as Full − blank (+30) instead? | Yes, cite Full − blank and report G11 as registered. |
| P4 | E011 cannot answer its question: Full was 200/200 (F-table). Build harder chart pairs, or drop the question? | Drop it for now; the RefCOCO result (G18) is the stronger evidence for pruning damage. |
| P5 | G18: FastV − Random on W1 is −8 [−18, 2] at n = 100 (on kept items −11.4 [−21.6, −1.1]). Run a 300-item confirmation? | Yes, after E023's noise floor, W1 only, FastV and Random and Full. |
| P6 | Approve the thresholds and design of each new experiment before its server run (E021 / G22, E022 / G23, E023 / G24). | Review when you read their READMEs. |
| P7 | The to-do's two "later" items: (4) does the image leak into the answer through the question's prefill, and (5) a short hide-and-return window. E015 has run, so these need a new experiment (teacher-forced, over E013's traces). The masking policies exist and are tested. | Build it after E023, about 1 GPU-h. |
| P8 | The corrected DSTP runs of E010 will be on torch 2.11.0; G11's `full` / `fastv33` were on 2.15.0. Compare DSTP with E013's `full` and `fastv33` (same stack, 83 Vision Dominant problems), or rerun `full` and `fastv33` too? | Compare with E013's; no extra GPU. Do not rerun G11's deciding conditions: it passed exactly on its threshold. |
| P9 | G19 failed (the split does not survive reasoning), so E019 (G20) and E020 (G21) are blocked. E018's on-fail rule leaves it to you whether G20 runs on W1/R1 only. Decide this before P2. | Run G20 on W1/R1 only, as a written amendment before any E019 run: whether the RefCOCO loss is selection or budget is still open, and G18 showed the loss is real. Leave G21 (DSTP on W2/R2) unrun. |
