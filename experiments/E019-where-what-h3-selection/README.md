# E019: Where vs what, G3 (H3): selection or budget?

- **Created:** 2026-12-17 · **Status:** ✗ G20 failed (`budget`), 2026-12-24; thresholds from the human's plan · **Gate:** G20 (the plan's G3 (H3))
- **Design:** [research/where_vs_what_design.md](../../research/where_vs_what_design.md) · **Decision:** [0012](../../research/decisions/0012-where-vs-what.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tier:** gate only ([config.gate.yaml](config.gate.yaml)). On the server: `./ck smoke E019` (DivPrune and Downsample on 2 RefCOCO items: the projector path and the token ratio on the real model), then `./ck run E019`, then `./ck report E019`.

## Pre-registration (written 2026-12-17, before any run; do not edit afterwards)

**Question (H3).** Is the *where* loss caused by *which* tokens FastV keeps (selection) or by *how many*
(budget)?

**Runs** (8 conditions), Thinking, all four datasets:
- `divprune`: DivPrune's greedy max-min diversity set over the projector output, 25 %, masked as FastV masks;
- `downsample`: the image resized so the encoder emits about 25 % of the tokens, covering the whole image at
  lower resolution.

Full is read from E016; FastV from E017 (W1, R1) and E018 (W2, R2).

**Fixed protocol** (all five gates; [design](../../research/where_vs_what_design.md)):
- The same 100 seeded items per dataset in every condition. Greedy decoding, one seed. Thinking cap 8,192
  tokens; Instruct cap 512.
- Logged per item: output length, truncation (`hit_cap`), whether thinking finished (`think_closed`), whether
  an answer parsed, and the measured budget (`visible_visual_frac`).
- Stats: paired differences in points with bootstrap 95 % CIs, an exact sign/McNemar test, and Holm within the
  gate. The decision uses the point estimates, as the human's plan writes them.
- Thresholds are the human's (plan of 2026-12-17). They are not changed here.

**Decision rule (G20).**
- **Selection problem (pass)** if one method recovers ≥ **half** of FastV's loss on **both** W cells
  (recovery = (method − FastV) / (Full − FastV)), while staying within **3** points of FastV on **both** R
  cells (method ≥ FastV − 3).
- A W cell where FastV lost nothing gives no recovery.
- Otherwise: **budget**.
- Reported: each method's measured budget against FastV's; DivPrune's GT-box coverage; box diagnostics.

**On fail (budget).** "Where" needs dense detail everywhere, not smarter selection. The method direction becomes
coarse full-image context plus fine detail on demand (human).

**Unlocks.** The method direction (human): coverage-aware selection (selection) or coarse context + detail on demand (budget).

**Cost.** 8 conditions × 100 items: about 2–4 h.

## Amendment 1 (2026-12-22, the human's request; written before any E019 result reached the laptop)

The human's walkthrough on 2026-12-22 asked every where-vs-what gate from E016 on to filter by item, not by task.
E019 may already have run on the server. No result of it had been seen here when this was written.
- **Added, reported only:** the gate's analysis is repeated on the items where the image changes the answer.
  An item counts when it is right with the full image (score ≥ 0.5) and wrong with the gray one, in E016's
  runs of the same model and dataset. Its keys are `filtered/*`, and it is a section at the end of analysis.md.
  Recovery is computed on the kept items of each W cell, with the same formula.
- **Unchanged:** the conditions, the items run (all of them), the config, the decision rule, and `gate/*`. The
  gate is decided on all items, as pre-registered.
- **A bias to keep in mind when reading it:** Full is right on every kept item by construction, so a difference
  from Full there also holds Full's own run-to-run luck. Differences between two pruned conditions do not.
- `./ck analyze E019` adds the readout to runs already made, with no rerun.

## Amendment 2 (2026-12-22, delegated by the human, decision 0015; written before any E019 run)

G19 failed, and E018's on-fail rule leaves open whether this gate runs on W1 and R1 only. It does.
- **Runs (6, not 8):** `divprune`, `divprune-k0` and `downsample` on RefCOCO (W1) and TextVQA (R1). CountBenchQA and
  ChartQA are dropped.
- **Requires** G18 instead of G19. G19 stays failed.
- **Decision rule, same thresholds, fewer cells:** selection if `divprune` or `downsample` recovers >= half of FastV's
  loss on W1 while staying within 3 points of FastV on R1. Otherwise budget.
- **`divprune-k0` is reported only.** It hides the dropped tokens in every layer, DivPrune's published placement, and
  so matches Downsample's budget over all layers better than the layer-2 arms do. It cannot make the gate pass.
- **What a pass means:** a claim about RefCOCO, not about "where" in general.
- **If E023 puts the 3-point tolerance inside the noise,** report R1 with its CI and call the verdict unresolved.
- **Cost:** about 1-2 h.

## Runs

| Date | Conditions | Commit | Result |
|---|---|---|---|
| 2026-12-23 | `t-{refcoco,textvqa}-{divprune,divprune-k0,downsample}`, 100 items each | `5303164`, and `8255aaf` for most of Downsample (both with local changes). Only the MathVerse scorer differs between them | `results/` (curated from `runs/E019-where-what-h3-selection/`) |

Every condition was interrupted and resumed: four crashes with a cuDNN attention error, the rest stopped by hand. In
the two crash waves seven and then six 4B processes shared the 80 GB GPU at about 14 GB each, so memory is the likely cause.
All 600 items are there once, in E016's order.

## Results

Tables: [results/analysis.md](results/analysis.md). Audit: [results/audit.md](results/audit.md), 600 of 600 items
rescore to the stored score. The committed analysis, rerun here, gives the server's values exactly.

| Condition (25 % of the tokens) | RefCOCO | recovery | TextVQA | against FastV | meets both rules |
|---|---|---|---|---|---|
| Full (E016) | 88.0 | | 77.0 | | |
| FastV (E017) | 61.0 | 0 | 77.5 | 0 | |
| **DivPrune** | 73.0 | **0.44** (needs 0.50) | 74.7 | **−2.8** [−9.2, 3.5] (allowed −3) | no |
| **Downsample** | 80.0 | **0.70** | 68.9 | **−8.6** [−16.3, −1.2] | no |
| DivPrune from layer 0 (reported) | 73.0 | 0.44 | 72.5 | −5.0 [−11.6, 1.3] | no |

- **Downsample beats FastV on RefCOCO** by 19.0 points [9.0, 29.0], Holm p 0.005. Its TextVQA loss has p 0.017, and
  0.085 after Holm.
- **DivPrune against FastV on RefCOCO** is +12.0 [2.0, 23.0], Holm p 0.17.
- **On the items where the image changes the answer** the reading is the same: recovery 0.45 and 0.72, TextVQA −2.7
  and −10.9.
- **Kept-token prediction** ("DivPrune keeps the interior and the border"): it keeps 0.237 of the interior, 0.282 of the
  border and 0.255 outside, close to an even spread.
- **E023's check:** the 3-point tolerance is above rerun noise (band 1.2), so Amendment 2's "unresolved" clause does not
  apply. The CIs over items are still wider than 3 points.

**Exploratory** ([exploratory.py](exploratory.py), [results/exploratory.md](results/exploratory.md); decided after the data):
- **The verdict is not firm.** DivPrune missed by 2 RefCOCO items. When items are resampled, one of the two methods
  meets both rules in 24 % of the draws.
- **No method is best at both tasks.** The RefCOCO minus TextVQA contrast between Downsample and FastV is +27.6
  [15.3, 40.4]. Downsample costs both tasks 8 points against Full. FastV costs 27 and 0.
- **DivPrune is not resolved from random selection on RefCOCO** (+4.0 [−6.0, 15.0]; random recovers 0.30). It is on
  TextVQA (+17.8 [8.3, 27.3]).
- **With a stricter overlap (IoU ≥ 0.7) only Downsample stands out:** Full 83, Downsample 68, DivPrune 47, random 45, FastV 41.
  Downsample − DivPrune is +21.0 [9.0, 33.0].
- **Seeing the dropped tokens in layers 0 and 1 made no resolved difference:** DivPrune from layer 2 or from layer 0 differs by
  0.0 [−3.0, 3.0] on RefCOCO and 2.2 [0.0, 5.2] on TextVQA.
- **FastV and Downsample solve different items.** One of the two is right on 86 % of RefCOCO (FastV with its own rerun: 62 %, Full:
  88 %) and scores 81.7 on TextVQA. This is an upper bound with twice the budget, not a method.
- Downsample's TextVQA losses are mostly misread letters and digits, for example "BREED" for "BRUGAL" and 11:58 for 11:05.

## Gate decision

**G20 FAILED** (2026-12-24): `budget`, by the registered rule on point estimates. **(human)** decides the direction. The
registered reading is coarse full-image context plus fine detail on demand.

## Conclusion

- **What the data support.** At a quarter of the tokens, how they are spent changes RefCOCO by up to 19 points, so the
  FastV loss is not the budget alone. The best scheme is still 8 points [2, 14] below Full, so it is not selection alone
  either. The word `budget` must not be quoted as "where needs dense detail everywhere".
- **What stays open.** Downsample differs from the masked methods in three ways: it covers the image evenly, its
  encoder sees a smaller image, and its tokens form a complete grid with consecutive positions. This gate cannot separate them.
  E027 tests the positions.
- **Known in the literature.** Plain downsampling was already reported to beat many token compression methods (arXiv
  2510.07143, ACL 2026; seen in a search, not read yet). FastV's loss on localisation is also known (`endo2025feather`). The part
  that may be new is the opposite result on the two tasks in a thinking model.
- **Limits.** One model, 100 items per task, two tasks. A claim needs a second model family (decision 0018).
