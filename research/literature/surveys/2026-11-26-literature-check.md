---
date: 2026-11-26
type: survey
source: primary pages fetched 2026-11-24 and 2026-11-26 (arXiv abs/html, ACL Anthology, HF dataset viewer)
status: verification of a reading list the human received; only verified claims may be cited
---

# Literature check for the analysis paper

A reading list (links carrying `utm_source=chatgpt.com`) proposed the core papers for the new
direction. Each item was checked against its primary page.

| Paper | Exists | Venue as stated on primary page | Causal per-step reliance on image regions? | Note |
|---|---|---|---|---|
| DSTP, arXiv 2604.12358 | yes | none (arXiv preprint); the list said ECCV 2026 | no: attention similarity | read in full (main text); [note](../papers/kim2026dstp.md) |
| VisiPruner, EMNLP 2025 | yes | EMNLP 2025 | not determined (abstract only) | the "attention ≠ utility" sentence was not found; [note](../papers/fan2025visipruner.md) |
| DyVTE, arXiv 2411.19628 | yes | none on arXiv; the list said NeurIPS 2025 | layer-wise exit, not per step | [note](../papers/wu2024dyvte.md) |
| Blink, CVPR 2026 | unverified | — | — | CVF page returned 403 |
| "When Looking Is Not Enough", arXiv 2605.11559 | yes | none | no: attention structure | [note](../papers/cao2026laplacian.md) |
| "Transcoders Trace Visual Grounding…", arXiv 2605.22902 | **withdrawn** | — | — | "Later experiments showed that the reported results are not correct." Do not cite |
| Hallucination backtracking (PMC link) | not checked | — | — | |
| Seeing Far and Clearly (CVPR 2025) | not checked | — | — | |
| Visual CoT (NeurIPS 2024 D&B) | not checked | — | — | candidate source of evidence boxes |
| RSVP (ACL 2025), VGR (ICLR 2026), image-grounded CoT survey (ACL 2026) | not checked | — | — | |

## Datasets with evidence regions
- **ScreenSpot-Pro:** every item has a ground-truth target box (verified 2026-11-15; loader in repo).
- **V* Bench** (HF `craigwu/vstar_bench`): 191 multiple-choice items; no box field visible in the
  viewer (images, question, category, label). Boxes may exist in the original release; not checked.
- **Visual CoT:** to check.

## Gap (tentative)
None of the papers read measures, per decoding step, the causal effect of hiding an image region on
the model's next prediction, or uses ground-truth evidence regions to test whether reliance lands on
the right region. Re-check before submission: the field moves fast.
