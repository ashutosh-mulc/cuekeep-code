# 0012: Narrow to "where vs what" under visual-token pruning (E016–E020, G17–G21)

- **Date:** 2026-12-17
- **Status:** accepted (decided by the human)

## Context
The step back (2026-12-16, [stepback_2026-12-16.md](../stepback_2026-12-16.md)) reviewed E000–E014:
- Paging was dropped on 2026-12-03.
- G12 failed (`no_gap`).
- G14 passed inside rerun noise (Q25, Q26).
- DSTP's trigger looked busy and unselective in G11 and G12.

E014 and E015 (DSTP's detector, and a teacher-forced step × layer map) were approved the same day and are
ready for the server. The human then decided to step back again: "dstp is making things more local". They gave
a narrow plan with one question, two task families, two models and a few methods. Every stage is a gate with a
written rule.

## Options considered
1. Continue the MathVerse line (E014, E015) only.
2. Adopt the human's narrow plan: does attention-ranked pruning keep *what* but lose *where* in a thinking
   model, does reasoning change that, and is it selection or budget?
3. Both, in parallel on the server.

## Decision
Option 2 is the new main line, built as E016–E020 with gates G17–G21 and the human's thresholds unchanged
([where_vs_what_design.md](../where_vs_what_design.md)). E014 and E015 stay pre-registered and runnable. The
human decides whether they still run; the plan puts MathVerse and step-level KV masking out of scope until its
gates pass.

## Consequences
- New code:
  - four dataset loaders and scorers (box IoU on Qwen3-VL's 0–1000 boxes, VQA accuracy, relaxed accuracy,
    exact count);
  - the Instruct control (`models.instruct`);
  - three conditions: Random, DivPrune, Downsample;
  - kept-token maps and GT-box coverage;
  - analyzers with paired bootstrap CIs, exact sign/McNemar tests and Holm.
- The runs need the Hub datasets on the server: RefCOCO val and TextVQA val download whole splits, about 1–2 GB.
- The first server step is `./ck smoke E016`: real answers on 3 items per Full condition, to check parsing
  before the 16-condition run.
