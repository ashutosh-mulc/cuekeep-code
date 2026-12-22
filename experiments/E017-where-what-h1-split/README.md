# E017: Where vs what, G1 (H1): does the split replicate in the thinking model?

- **Created:** 2026-12-17 · **Status:** ✓ G18 passed (2026-12-22, from decoded run 2026-12-21) · **Gate:** G18 (the plan's G1 (H1))
- **Design:** [research/where_vs_what_design.md](../../research/where_vs_what_design.md) · **Decision:** [0012](../../research/decisions/0012-where-vs-what.md) · **Provenance:** [provenance.yaml](provenance.yaml)
- **Tier:** gate only ([config.gate.yaml](config.gate.yaml)). On the server: `./ck run E017`, then `./ck report E017`.

## Pre-registration (written 2026-12-17, before any run; do not edit afterwards)

**Question (H1).** In Qwen3-VL-4B-Thinking, does FastV at 25 % keep *what* (R1 TextVQA) but lose *where*
(W1 RefCOCO), as it did in test 2 on Qwen2.5-VL-7B (TextVQA 77.8 vs 76.4; RefCOCO 40.6 vs 90.2)?

**Runs** (4 conditions): `t-refcoco-random`, `t-refcoco-fastv`, `t-textvqa-random`, `t-textvqa-fastv`, all at
keep ratio 0.25 from layer 2.
- Random: a uniform random kept set, fixed per item, masked exactly as FastV masks. It is the budget-only control.
- Full is read from E016 (not rerun).

**Fixed protocol** (all five gates; [design](../../research/where_vs_what_design.md)):
- The same 100 seeded items per dataset in every condition. Greedy decoding, one seed. Thinking cap 8,192
  tokens; Instruct cap 512.
- Logged per item: output length, truncation (`hit_cap`), whether thinking finished (`think_closed`), whether
  an answer parsed, and the measured budget (`visible_visual_frac`).
- Stats: paired differences in points with bootstrap 95 % CIs, an exact sign/McNemar test, and Holm within the
  gate. The decision uses the point estimates, as the human's plan writes them.
- Thresholds are the human's (plan of 2026-12-17). They are not changed here.

**Decision rule (G18).**
- **H1 holds (pass)** if FastV − Full ≤ **−15** points on W1 **and** ≥ **−3** points on R1.
- If the W1 loss is **< 10** points (FastV − Full > −10): the split was Qwen2.5-VL-specific. Stop and write it
  up as a negative result (human).
- Otherwise: **borderline**. The plan allows a 50 % budget run only in this case (human).
- Reported: Random's Δ on W1 and R1; FastV − Random on W1; the box diagnostics against Full (IoU, area ratio,
  edge shifts by thirds); the kept-token coverage of the GT box (interior vs border ring).

**On fail.** Negative: record it, and stop this line (human). Borderline: the human decides on the 50 % budget.

**Unlocks.** G19 (E018).

**Cost.** 4 conditions × 100 items: about 1–2 h (re-estimated by G17).

## Runs

| Date | Conditions | Commit | Result |
|---|---|---|---|
| 2026-12-21 | `t-refcoco-fastv`, `t-refcoco-random`, `t-textvqa-fastv`, `t-textvqa-random` (n=100 each, keep=0.25 from layer 2) + `analysis` | `2a042e0` (dirty) | `runs/E017-where-what-h1-split/analysis/analysis.md` |

## Results

From `runs/E017-where-what-h1-split/analysis/analysis.md` (n=100 per condition, paired against E016 Full):

- **FastV 25 % vs Full:**
  - W1 `refcoco`: `61.0` vs `88.0` → `-27.0` pts `[-37.0, -17.0]` (p Holm `0.000`; `<= -15` threshold met)
  - R1 `textvqa`: `77.5` vs `77.0` → `+0.5` pts `[-4.1, 5.0]` (p Holm `0.549`; `>= -3` threshold met)
- **Random 25 % vs Full:**
  - W1 `refcoco`: `69.0` vs `88.0` → `-19.0` pts `[-27.0, -11.0]` (p Holm `0.000`)
  - R1 `textvqa`: `56.9` vs `77.0` → `-20.1` pts `[-29.2, -10.9]` (p Holm `0.001`)
- **FastV − Random on W1:** `-8.0` pts `[-18.0, 2.0]` (p Holm `0.370`).
- **Box & coverage diagnostics (RefCOCO):** median IoU with Full `0.695` (FastV) / `0.686` (Random); GT box kept-token share (interior / border ring / outside): FastV `0.197 / 0.312 / 0.260` (22.0 % interior > border), Random `0.254 / 0.248 / 0.251` (50.0 % interior > border).

## Gate decision

**G18 PASSED (H1 holds)** (2026-12-22): FastV 25 % loses *where* (`-27.0` pts on W1 RefCOCO) while keeping *what* (`+0.5` pts on R1 TextVQA) in Qwen3-VL-4B-Thinking. Unlocks G19 (`E018-where-what-h2-reasoning`).

## Audit and exploratory follow-ups (2026-12-22, after the results; not pre-registered, they decide nothing)

- **Checked.** The G18 analysis was rerun on the laptop from the decoded rows (`./ck analyze`'s code, without
  writing). All 9 summary values match the server's. Each condition's config matches `config.gate.yaml`
  except the server's dataset paths (`from_disk`), the run prefix and the recorded G17 override. The server's
  local code changes are not in the archive (a plain `encode_dir.sh` of `runs/`, not `./ck report`). Curated
  copies of the runs and the analysis: `results/`.
- **The pre-registered kept-token prediction failed.** It said FastV keeps the box interior and drops the
  border. FastV keeps `0.197` of the interior cells, `0.312` of the border ring and `0.260` outside the box,
  against `0.25` of each for random. FastV keeps *less* of the referred object than chance, and more of its edge.
- **Exploratory** ([exploratory.py](exploratory.py) → `results/exploratory.md`):
  - On the 88 items Full solves, the share of the gold box that FastV kept separates the items it keeps
    from the ones it loses: AUROC `0.79 [0.68, 0.89]` (random: `0.55 [0.39, 0.70]`). The gap holds in each
    third of box size.
  - FastV's 30 lost items: 14 near misses (IoU 0.25–0.5), 7 low overlap, 6 no overlap, 3 unparsed.
  - FastV − random on TextVQA: `+20.6 [+11.7, +29.6]` points, 27 items better and 4 worse.
  - Pruning lengthens traces: FastV's RefCOCO trace is at least twice Full's on 15 items. Random's TextVQA
    trace is at least twice Full's on 29 items, with 7 cap hits (Full: 1).
  - E016's smoke rerun reproduced 18 of 18 answers. That is too few to set a floor on these tasks.
- **Reading.** The outcome split replicates (H1). Its explanation changes: the grounding loss goes with
  FastV's ranking missing the referred object, not with a dropped border. G20 (DivPrune, downsampling) now
  has a sharper prediction: a selection that covers the image should recover RefCOCO.

### Full audit (2026-12-22, later the same day; not pre-registered, it decides nothing)

- **Scores and runs** (`python scripts/audit_wherewhat.py E017` → [results/audit.md](results/audit.md)). All 400
  items rescore to their stored scores from the raw outputs with the committed scorer, so the server's unknown
  local changes did not reach the scoring. Every pruned item masked 34 layers at every generated token, with a
  visible share of 0.249 to 0.250. Both conditions of each task ran the same 100 ids.
- **The asymmetry belongs to FastV's selection** (`results/exploratory.md`, section G). Change on RefCOCO minus
  change on TextVQA: FastV `−27.5 [−38.5, −17.0]`, random `+1.1 [−11.4, +13.2]`, difference `−28.6 [−42.3, −15.4]`.
  Random costs both tasks about 20 points.
- **The RefCOCO loss does not hinge on the IoU threshold** (H). FastV − Full is `−15 / −27 / −42` points at IoU
  `0.3 / 0.5 / 0.7`, and mean IoU falls by `0.265 [0.203, 0.330]`. Median IoU drops from 0.92 (Full) to 0.60 (FastV)
  and 0.68 (random): both selections blur the boxes, also on items still scored correct. On all 100 items FastV
  cannot be told apart from random on locating at any threshold.
- **Each selection loses the items where it kept little of the object** (F). 13 items are lost under both (6.8
  expected if losses were independent, p = 0.001), and they have the smallest boxes. On the 17 items only FastV
  loses, FastV kept 0.15 of the box (random 0.25). On the 7 items only random loses, FastV kept 0.37 (random 0.22).
- **The model says the object is not there** (J). In 5 FastV traces, all wrong, the model states that the named
  object is absent ("there's no white shirt", "maybe there's no brown stationwagen here"). FastV kept 0.13 to 0.17
  of the box in each. Random: 1 such trace. Full: none.
- **What the model still reads** (I). On TextVQA, FastV gives Full's answer on 82 of 100 items, random on 60.
- **Wall time** (K). The four conditions took 1.0 h of wall time against E016's estimate of 0.3 h. Tokens per
  second match Full's. The pruned runs write 2 to 4 times as many tokens, mostly in the 2 to 7 traces per condition
  that reach the 8,192-token cap. G19 to G21 will likely take longer than E016's estimates by a similar factor.

### Item-level filter (2026-12-22, the human's request; after the results, it decides nothing)

The same comparisons on the items where the image changes the answer: right with Full and wrong with the gray
image in E016's Thinking runs (RefCOCO 88 items, TextVQA 77). Full: [results/item_filter.md](results/item_filter.md).

| Comparison | All items (the gate) | Kept items |
|---|---|---|
| FastV − Full, W1 RefCOCO | −27.0 [−37.0, −17.0] | −34.1 [−44.3, −23.9] |
| FastV − Full, R1 TextVQA | +0.5 [−4.1, 5.0] | −2.3 [−7.3, 1.6] |
| Random − Full, W1 | −19.0 [−27.0, −11.0] | −22.7 [−31.8, −14.8] |
| Random − Full, R1 | −20.1 [−29.2, −10.9] | −30.4 [−40.5, −20.3] |
| FastV − Random, W1 | −8.0 [−18.0, 2.0] | −11.4 [−21.6, −1.1] |

- H1's rule gives `holds` on the kept items too. The reading margin is thin there: −2.3 against the −3 limit.
- On the kept items Full is right by construction, so the "− Full" rows also hold Full's own run-to-run luck.
  E016's smoke rerun repeated 18 of 18 answers, so that luck is probably small on these short traces.
  FastV − Random carries no such bias. Its CI now excludes 0: on the items that need the image, FastV grounds
  worse than random selection at the same budget. This is exploratory (decided after the data), and the
  bootstrap CI and the Holm-adjusted p (0.128) disagree, so it is a lead, not a finding.
