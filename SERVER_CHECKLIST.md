# Server checklist (GPU agent)

Rewritten 2026-12-03; commands changed to `./ck` on 2026-12-08; G14's round done on 2026-12-08 and recorded
on 2026-12-14; G15 (E014) added 2026-12-15; G16 (E015) added 2026-12-17; the "where vs what" gates G17–G21
(E016–E020) added 2026-12-17. Updated 2026-12-24: E015, E019 and E023 are recorded, and the memory figures are corrected.

**This round** ([decisions/0016](research/decisions/0016-protect-the-opening.md)). E014 to E019, E023 and E024 have run. E020
and E022 are not run, and the E010 and E011 DSTP reruns are replaced by E025.

**While E025 is running, do not `git pull` or `uv sync` on this server (new on 2026-12-26).** Each condition loads the code when
it starts, and `fastv-matched` and `prompt-matched` start only after `sched256` has finished. A pull in between would run them on
other code than the other four. This holds for every step below that starts with `git pull`, also on another card. What to do
once E025 has finished is under **After E025 has finished**.

**Before you start anything (new on 2026-12-24):**

1. **Memory.** A 4B condition holds about **14 GB** of the card (`nvidia-smi`), not 10. Run at most five on one 80 GB card, and
   count what is already there. With seven and then six on the card, five conditions crashed on 2026-12-23. To start fewer:
   `./ck run E025 --gpus 0 --jobs 2`.
2. **Downloads.** E025, E026 and E027 download data or models. E023's first starts failed because the shell was in offline mode.
   Run this first in the same shell:
   ```bash
   unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
   ```
3. **If a condition stops with `Expected mha_graph.execute(...).is_good() to be true`,** the card was most likely out of memory.
   Wait until fewer jobs share it, then give the same `./ck run` command again. Finished items are kept.
4. **Send results with `./ck report <E###>`,** not `encode_dir.sh`. Only the report includes this machine's local changes.
5. **`git pull` first.** G25 is recorded as passed there. Without the pull, E025 and E026 start only in a checkout that holds
   E024's finished analysis (`runs/E024-protect-the-opening-gate/analysis`).

**Now, on idle GPU time:** E027 ([README](experiments/E027-position-ids-after-fastv-original-vs-renumbered/README.md)),
a finding study without gates. It does not wait for any step below. Use a card that E025 and E026 do not use.

| | Step | Time |
|---|---|---|
| ☐ | `git pull`, `uv sync`, then `./ck dryrun E027` | minutes |
| ☐ | `./ck smoke E027 --gpus 1` (downloads GLM-4.1V Thinking and Base, about 20 GB each) | under an hour |
| ☐ | `./ck run E027 --gpus 1`, then `./ck report E027`. RefCOCO and TextVQA first, MathVerse last | a few hours, then about a day |

E027's smoke: if only `gb-` rows fail to parse (GLM Base may not follow the prompt), start the run anyway and send the
report. If anything else fails, do not start. About 22 GB per GLM condition (estimate) and 14 GB per 4B condition. If you stop
the run early, do `./ck analyze E027` before the report.

| | Step | Time |
|---|---|---|
| ☐ | 0: `git pull`, `uv sync`, `./ck check`. If git refuses the pull, see the commands below | |
| ☐ | 1: rescore the finished MathVerse runs, on the machines that hold them (no GPU). Commands below | minutes |
| ☑ | 2: E023, rerun noise. **G24 passed** (recorded 2026-12-24). Do not rerun | done |
| ☑ | 3: E024, whole image for 256 steps, then FastV. **G25 passed** (recorded 2026-12-24). Do not rerun | done |
| ☑ | 4: E019, DivPrune and Downsample. **G20 failed**, `budget` (recorded 2026-12-24). Do not rerun | done |
| ☑ | 5: E015, DSTP rerun. **G16 stays failed** (recorded 2026-12-24). Do not rerun. One folder to rename, below | done |
| ☑ | 6: E025, the main run. **G26 passed** (recorded 2026-12-28). Do not rerun | done |
| ☑ | 7: E026, the 8B model. **G27 passed** (recorded 2026-12-25). Do not rerun | done |
| ☑ | 8: E021, early image cutoffs. **G22 failed**, `flat` (recorded 2026-12-25). Do not rerun | done |

**After E025, or on a card it does not use:** E028 ([README](experiments/E028-frozen-at-the-prompt-benchmark-or-model/README.md)).
Not before the laptop has pushed it and `./ck dryrun E028` has passed there.

| | Step | Time |
|---|---|---|
| ☐ | `git pull`, then `./ck smoke E028 --gpus 0`, and send the report. It shows how long the traces are | not measured |
| ☐ | Wait for the human's go-ahead on the cost, then `./ck run E028 --gpus 0` and `./ck report E028` | Qwen Thinking on MathVerse about 8 h, the rest not measured |

**After E028, or on a card it does not use:** E029 and then E030, the comparison with VisionPulse
([decisions/0019](research/decisions/0019-reimplement-visionpulse.md)). Not before the laptop has pushed them and
`./ck dryrun E029 E030` has passed there.

| | Step | Time |
|---|---|---|
| ☐ | `git pull`, `uv sync`, then `./ck dryrun E029 E030` | minutes |
| ☐ | `./ck smoke E029 --gpus 0`, then `./ck report E029` and send it | not measured |
| ☐ | `./ck run E029 --gpus 0`, then `./ck report E029`. It checks our VisionPulse on ChartQA against the paper | not measured, a rough estimate is 12 job-hours |
| ☐ | Stop here. E030 waits for the laptop to record G29 as passed in `experiments/gates.yaml` and push it, and for the human's go-ahead on its cost | |
| ☐ | `git pull`, `./ck smoke E030 --gpus 0`, then `./ck report E030` and send it | not measured |
| ☐ | `./ck run E030 --gpus 0`, then `./ck report E030` | about 80 job-hours for the Qwen conditions (an estimate from E025's), GLM not measured |

- **G29** passes when VisionPulse is within 8 points of the full model at 10 % and within 10 points at 5 %, and hiding the
  image from layer 17 on costs at least 20 points. FastV is reported only. `analysis.md` prints the verdict. The laptop records it.
- **If G29 fails, do not start E030.** Send the report. For `does_not_replicate`, one rerun with a later first pruned layer
  is fixed in E029's README, and the laptop sends the command for it. `uninformative` gets no rerun. The human decides.
- E030 decodes greedily. E029 samples at temperature 0.7, as the paper does, so two runs of E029 need not agree.
- If `q-vp10` of E030 is started over with `--fresh`, start `q-stepk`, `q-oncek` and `q-prefillk` over too, because their
  budgets come from it. The GLM conditions likewise.
- The E030 smoke needs G29 in the ledger. A smoke run writes into its own folder and does not see E029's analysis.
- `q-dstpbudget` in E030 reads E025's `dstp` run and is not part of `./ck run E030`. Once E025's `dstp` has finished, run
  `./ck run E030 --gpus 0 --only q-dstpbudget`, then `./ck report E030`. The analysis is then rewritten with it.
- A failed GLM condition holds back the analysis although GLM decides nothing. If only `g-` conditions failed, run
  `./ck analyze E029` (or `E030`), then `./ck report`.
- Memory: about 14 GB per Qwen condition and about 22 GB per GLM condition (estimates). With three jobs, give the run
  the card alone.

**After E025 has finished:** its new comparison, then E031
([README](experiments/E031-what-the-schedule-needs-after-the-opening/README.md)). E031 reads E025's finished runs as its
reference arms. Not before the laptop has pushed it and `./ck dryrun E031` has passed there.

| | Step | Time |
|---|---|---|
| ☐ | `./ck status E025`: all six conditions done. Only then `git pull`, then `uv sync` | minutes |
| ☐ | `./ck analyze E025`, then `./ck report E025`, and send it. The new comparison is analysis only, nothing is rerun | minutes, no GPU |
| ☐ | `./ck dryrun E031` | minutes |
| ☐ | `./ck smoke E031 --gpus 0`, then `./ck report E031` and send it | not measured |
| ☐ | Wait for the human's go-ahead on the cost, then `./ck run E031 --gpus 0` | about 40 job-hours for Qwen and 20 for GLM (estimates from E025's) |
| ☐ | `./ck report E031` | minutes |

- E031 never reruns E025, and it cannot do without it. Keep `full`, `sched256`, `fastv-matched` and `prompt-matched` under
  `runs/E025-protect-the-opening-main/` as they are.
- The new `analysis.md` of E025 prints a reading called D1. It changes nothing about G26.
- `./ck dryrun E031` first dry runs E025 in a temporary folder, to have references. It does not touch the real runs.
- What to look for in the smoke: in `q-drop256`, `g-drop256` and `g-sched256` rows with more than 256 `output_tokens`,
  `masked_calls` is above 0. In `q-small` and `g-small` rows, `visual_tokens` is below `full_visual_tokens`.
- In the smoke, `q-small` and `g-small` get a fixed share of 0.42. In the real run `q-small` takes it from E025's `sched256` and
  `g-small` from `g-sched256`. If you start `g-sched256` over with `--fresh`, start `g-small` over too.
- A failed GLM condition holds back the analysis although GLM decides nothing. If only `g-` conditions failed, run
  `./ck analyze E031`, then `./ck report E031`.
- Memory: about 14 GB per Qwen condition and about 22 GB per GLM condition (estimates). With three jobs, give the run the card
  alone.

Step 0, only if git refuses the pull. These keep the edits made on this machine:

```bash
# "Your local changes would be overwritten"
git stash && git pull && git stash pop
# "Divergent branches" (history was rewritten on 2026-12-23)
git stash && git fetch && git reset --keep origin/main && git stash pop
```

With no local edits, leave out both `git stash` commands. If a file comes back with conflict markers, keep this
machine's value in it. `git diff` shows what is still local.

Step 1's commands:

```bash
./ck analyze E010 --runs runs/E010-no-image-control/20261127-131231-vd-* runs/E010-no-image-control/20261127-202754-vo-*
./ck analyze E013
./ck report E010 E013
```

Step 5's rename, where E015 ran. Until this is done, do not run `./ck analyze E015`: it would read the old DSTP backup as the
new run and report the old numbers.

```bash
cd runs/E015-image-need-by-step-and-layer
mv dstp.g16-original-20261222 dstp.old-g16-original-20261222
mv analysis.g16-original-20261222 analysis.old-g16-original-20261222
cd ../..
```

- Step 1: each `analysis.md` must end with `MathVerse scorer version 3` and must not say **Not rescored**. If it does, the
  run folder there lacks `outputs.jsonl.gz`: report it.
- After each later step: `./ck report <E###>`, and paste the file back.
- A smoke that ends with `SMOKE FAILED`: do not start that run. Send the report.
- Memory: about 14 GB per 4B condition (measured on 2026-12-23), and probably 20 to 25 GB per 8B condition (estimate).
- The times do not include the step logs added for E024 to E026, which slow each step somewhat.
- Every new DSTP row must carry `"dstp_reselect": "per_set"` and `"dstp_apply_from": "next"`.

Read this file before doing anything on the server.
- **How `./ck` works, and what to do when something fails:** [RUNNING.md](RUNNING.md).
- **All results so far:** [research/results.md](research/results.md).
- **The plan after this round:** [research/roadmap.md](research/roadmap.md).

**E032, exploratory, on an idle card** ([README](experiments/E032-prompt-or-opening-replay/README.md), no gate). It replays the models'
own traces to see what later reasoning inherits from the prompt and the opening. It needs no earlier run.

**If another experiment is running in this checkout, do not pull here.** Its conditions load the code when they start. Clone the repo into
a second folder and run E032 there. The model files are shared through the Hugging Face cache.

| | Step | Time |
|---|---|---|
| ☐ | In the folder for E032: `uv sync`, then `./ck dryrun E032` | minutes |
| ☐ | `./ck smoke E032 --gpus 1`, then `./ck report E032` and send it | minutes |
| ☐ | `./ck run E032 --gpus 1` | not measured. On T4 cards Qwen took about 5 GPU-hours and GLM 2.3, with 9 of the 12 arms |
| ☐ | `./ck report E032` and send it | minutes |

- `--gpus 1` is an example. Pick a card with about 45 GB free: both models run side by side (about 14 and 22 GB, estimates, plus long
  traces). With less, start one model at a time: `./ck run E032 --gpus 1 --only replay-qwen`, then `--only replay-glm`.
- If a problem fails, the others go on and the condition ends as **failed**, on purpose. Run `./ck run E032` once more. It tries only the
  missing problems. If they fail again, send the report as it is.
- Nothing is analysed on the server. The laptop reads the report with `analyze.py`.

**E036, gate G36, before E032 if both wait** ([README](experiments/E036-named-or-dependent-look-ups-on-real-models/README.md)). It is shorter and decides more. It draws its own
pictures, needs no dataset and no earlier run, and generates nothing. Run it in the second folder as well.

| | Step | Time |
|---|---|---|
| ☐ | `uv sync`, then `./ck dryrun E036` | minutes |
| ☐ | `./ck smoke E036 --gpus 1`, then `./ck report E036` and send it. `visible_right` should be 29 or more of 32 for every model. If not, stop | minutes |
| ☐ | `./ck run E036 --gpus 1`, then `./ck report E036` and send it | not measured, well under an hour per model (estimate). Stop and ask above 3 hours |

One model runs at a time, so about 25 GB free is enough (estimate).

## Progress

The laptop ticks these from the decoded reports; the server cannot push, so it does not tick them.
Legend: ☑ done · ◐ running · ☐ to do · ~ ran, not decided · ✗ dropped.

### Done in earlier rounds (do not rerun)

| | Gate | What ran | When | Run directory | Outcome |
|---|---|---|---|---|---|
| ☑ | G0 | Server environment | 2026-11-15 | `runs/E000-env-smoke/20261115-234047-gate/env.json` | passed |
| ☑ | G1 | E000, premise census | 2026-11-15 | `runs/E000-env-smoke/20261115-234047-gate` | passed |
| ☑ | G5 | E005, paging overhead, round 0 | 2026-11-15 | `runs/E005-paging-overhead-microbench/20261116-000009-gate` | failed (0.60× of a decode step; limit 0.15) |
| ~ | G3 | E003, attention shift, 6 runs | 2026-11-16 | `runs/E003-attention-shift/20261116-*-gate` | marginal in 5 of 6 runs; not decided |
| ☑ | — | uv environment, tests with CUDA | 2026-11-27 | `runs/E005-paging-overhead-microbench/20261127-113128-pytest` (torch 2.15.0+cu132) | passed |
| ☑ | G11 | E010, Vision Dominant arm (4 conditions) | 2026-11-27, 6.5 h | `runs/E010-no-image-control/20261127-131231-vd-*` | done |
| ☑ | G11 | E010, Vision Only arm (4 conditions) | 2026-11-27/28, 5.0 h | `runs/E010-no-image-control/20261127-202754-vo-*` | done |
| ☑ | G11 | E010 analysis | 2026-11-28 | `runs/E010-no-image-control/20261128-012946-analysis` | **passed**, exactly on the threshold, with truncation flagged (recorded 2026-12-03) |
| ☑ | G12 | E011, chart pairs (4 conditions + analysis) | 2026-11-27, 33 min | `runs/E011-counterfactual-chart-pairs/20261127-194228-*`, `20261127-201548-fastv-matched`, `20261127-202749-analysis` | **failed** (`no_gap`; full at ceiling), recorded 2026-12-08 |
| ☑ | G14 | E013, MathVerse image cutoff (7 conditions + analysis) | 2026-12-08, 7.9 h | `runs/E013-mathverse-image-cutoff-timing/{full,img-f0,img-f25,img-f50,img-f75,vo-img-f0,fastv33,analysis}` | **passed**, verdict `spread` with the noise flag raised (recorded 2026-12-14) |
| ☑ | G12 | E011, two repeats of the same config | 2026-12-07 | `runs/E011-counterfactual-chart-pairs/20261207-105647-*`, `20261207-121534-*`, `20261207-181029-fastv-matched` | same verdict; not needed |
| ☑ | G15, G16 | E014, E015 | 2026-12-21/22 | `runs/E014-*`, `runs/E015-*` | both failed |
| ☑ | G17 to G19 | E016, E017, E018 (where vs what) | 2026-12-21/22 | `runs/E016-*` to `runs/E018-*` | G17, G18 passed. G19 failed |
| ☑ | G24 | E023, rerun noise (10 conditions) | 2026-12-23 | `runs/E023-where-what-noise-floor/` | **passed**, `above_noise` (recorded 2026-12-24) |
| ☑ | G20 | E019, DivPrune and Downsample (6 conditions) | 2026-12-23 | `runs/E019-where-what-h3-selection/` | **failed**, `budget` (recorded 2026-12-24) |
| ☑ | G16 | E015, `dstp` rerun with the paper's re-selection | 2026-12-23, 8 min | `runs/E015-image-need-by-step-and-layer/dstp` | gate stays **failed**; DSTP repairs 0.9 % (recorded 2026-12-24) |
| ✗ | G13 | E012, evidence-mask timing on chart pairs | — | — | held after G12's `no_gap`; the question moved to G14 ([decisions/0011](research/decisions/0011-after-g12-timing-on-mathverse.md)). Do not run |

### Not run

| | Gate | Experiment | Why |
|---|---|---|---|
| ✗ | G2, G4, G6, G7 | E001, E004, E002, E006 (paging, full-model reference) | Dropped ([decisions/0009](research/decisions/0009-drop-paging-focus-attention-and-dstp.md)). Do not run |
| ✗ | G5, round 1 | E005 | Dropped with the paging work |
| — | G8–G10 | E007, E008 | Not built; nothing to run

## How this works

- **One command.** Everything below is `./ck` from the repo root ([RUNNING.md](RUNNING.md)).
  - Each condition writes one fixed folder, `runs/<experiment>/<condition>/`.
  - If anything stops or fails, run the same `./ck run` command again. It resumes where it stopped, in the same
    folders. Do not delete run folders.
- **The server cannot push to git.** The code comes from the laptop by `git pull`.
  - Changing files here is fine: nothing checks for a clean tree, and each attempt records the commit and
    whether there were local changes.
  - The changes never reach the repo; `./ck report` includes `git status` and `git diff`, so the laptop sees them.
- **If something fails,** a local fix to get unblocked is fine.
  - Report the error: `./ck report` includes the last lines of every failed log.
  - Carry on with the steps that do not depend on it.
- **Gate decisions are recorded on the laptop** from your report; you do not edit `experiments/gates.yaml`.
- **Keep every `.gz` file,** including G11's in `runs/E010-no-image-control/`. Each condition writes
  `outputs.jsonl.gz`, `tokens.jsonl.gz` and `steps.jsonl.gz` (full texts, token ids, per-step logs).
  - E013 reads G11's token ids, and its analysis checks G11's capped traces for loops.
  - `./ck report E013` brings back the full texts (`outputs.jsonl.gz`). Token ids and step logs stay here:
    the next analyses (DSTP's detector, per-step reliance) run on them here.
- **The GPU is shared** with other jobs; that is normal. Each condition holds its own copy of the model: about 14 GB for a 4B
  model with its KV. At most five of them fit on an 80 GB card.
- **Background reading:**
  - the pre-registration in `experiments/E013-*/README.md`;
  - [research/decisions/0011](research/decisions/0011-after-g12-timing-on-mathverse.md), which explains why
    this round runs it.
