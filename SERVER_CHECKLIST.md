# Server checklist (GPU agent)

Rewritten 2026-12-03; commands changed to `./ck` on 2026-12-08; G14's round done on 2026-12-08 and recorded
on 2026-12-14; G15 (E014) added 2026-12-15; G16 (E015) added 2026-12-17; the "where vs what" gates G17–G21
(E016–E020) added 2026-12-17.

**Next round (2026-12-22): the noise floor, then the follow-ups.** E014–E018 have run; their results are
on the laptop. Run these in order. Steps 2–5 are new experiments whose thresholds the human has not yet approved
([research/decision_queue.md](research/decision_queue.md), P6): ask before starting them.

| | Step | Status |
|---|---|---|
| ☐ | Step 0: `git pull`, `uv sync`, `./ck check` | |
| ☐ | Step 1: `./ck run E023 --gpus 0`: the noise floor, 10 reruns (about 3 GPU-h). Same weights as E016 (pinned revisions; a download error means the cache lacks them) | |
| ✗ | Step 2: E019 (G20) and E020 (G21): **do not run.** G19 failed, so both are blocked until the human decides (queue P8) | blocked 2026-12-22 |
| ☐ | Step 3: `./ck run E021 --gpus 0`: early image cutoffs and the detector window (about 5 GPU-h) | |
| ☐ | Step 4: `./ck smoke E022 --gpus 0`, then `./ck run E022 --gpus 0`: cutoffs on a FastV-pruned view (about 4 GPU-h) | |
| ☐ | Step 5: `./ck report E023` (and E021, E022 as they finish) and paste each file back | |

### DSTP rerun (added 2026-12-22): the token re-selection was wrong

After `git pull` and `./ck check`. These can run at the same time; each condition needs about 10 GB of GPU
memory, so with less than about 60 GB free, start E011 after E015 has finished.

| | Step | Status |
|---|---|---|
| ☐ | A: `./ck run E010 --only dstp --prefix vd- --set dataset.version=vision_dominant --gpus 0` (about 6 h) | |
| ☐ | B: `./ck run E010 --only dstp --prefix vo- --set dataset.version=vision_only --gpus 0` (about 5 h) | |
| ☐ | C: `./ck run E011 --gpus 0` (about 35 min) | |
| ☐ | D: on the machine where E013 ran: `./ck run E015 --only dstp --fresh dstp --gpus 0` (about 2 h). To resume after a stop, leave out `--fresh dstp` | |
| ☐ | E: `./ck report E010 E011 E015`, and paste the file back | |

If `./ck run` says a DSTP condition is "already finished" and "finished with a different config", that folder
holds the old variant: add `--fresh <condition>` once. To check a new run: E010 and E011 `dstp` rows carry
`"dstp_reselect": "per_set"`; E015 `dstp` rows carry `"reselect": "per_set"` under `settings`.

Read this file before doing anything on the server.
- **How `./ck` works, and what to do when something fails:** [RUNNING.md](RUNNING.md).
- **All results so far:** [research/results.md](research/results.md).
- **The plan after this round:** [research/roadmap.md](research/roadmap.md).

## Progress

The laptop ticks these from the decoded reports; the server cannot push, so it does not tick them.
Legend: ☑ done · ☐ to do · ~ ran, not decided · ✗ dropped.

### Next round (G17, E016): "where vs what" G0

| | Step | Status |
|---|---|---|
| ☐ | Step 0: `git pull`, then `./ck check` (tests and dry runs, now with E016–E020 on fake copies of the four datasets) | |
| ☐ | Step 1: `./ck smoke E016 --gpus 0`: 3 items of six Full conditions on the real models (four Thinking, two Instruct). The datasets and the Instruct model download first. `SMOKE.md` must show answers that parse: a box `[x1, y1, x2, y2]` on RefCOCO, a word on TextVQA, a number on CountBenchQA and ChartQA. Note the seconds per Thinking item. If a download fails, report the error instead of going on | |
| ☐ | Step 2: `./ck run E016 --gpus 0`: 16 conditions, 4 at a time, then the G17 analysis (about 2–5 h; the smoke's seconds per item give a better estimate) | |
| ☐ | Step 3: `./ck report E016`, and paste the file back | |

Later rounds, each after the laptop records the gate before it: `./ck run E017` (G18), then `./ck run E018`
(G19), then `./ck smoke E019` and `./ck run E019` (G20), and `./ck run E020` (G21). `./ck run` refuses a gate
whose prerequisite has not passed.

### On hold (G15, E014; G16, E015): run only if the human asks

| | Step | Status |
|---|---|---|
| ☐ | Step 0: `git pull`, then `./ck check` (tests and dry runs, now with E014 and E015) | |
| ☐ | Step 1: `./ck run E014`, on the machine whose `runs/E013-mathverse-image-cutoff-timing/<condition>/` folders have their `.gz` files (where E013 ran). CPU only, about a minute. If it says `steps.jsonl.gz is missing`, you are on a copy: go to the machine where E013 ran | |
| ☐ | Step 2: `./ck smoke E015 --gpus 0`: 2 traces on the real model. Note its time per problem (`seconds`) and `argmax_agreement` (should be close to 1). If seconds × 83 is above 6 hours, stop and report the smoke instead of running Step 3 | |
| ☐ | Step 3: `./ck run E015 --gpus 0`: conditions `map` and `dstp` side by side, then the G16 analysis (about 1 h; the smoke's estimate is better). If it says `tokens.jsonl.gz` or `run_config.json is missing`, run it where E013 ran | |
| ☐ | Step 4: `./ck report E014` and `./ck report E015`, and paste both files back (each a few thousand lines) | |

### Last round (G14)

| | Step | Status |
|---|---|---|
| ☑ | Step 0: `git pull`, `uv sync`, `./ck check` | done: torch 2.11.0+cu130 on an H100, commit `4f99348` |
| ? | Step 1: `./ck smoke E013 --gpus 0`: the forced close on the real model (about 10 min) | not reported (no `_smoke` folder in either archive); no longer needed: the main run's forced closes parsed in 60 of 61 traces |
| ☑ | Step 2: `./ck run E013 --gpus 0`: seven conditions and the analysis (about 7–9 h) | done 2026-12-08, 7.9 h; all seven conditions complete |
| ☑ | Step 3: report | sent as an `encode_dir.sh` archive of the run folder (decoded 2026-12-14), then as `./ck report E013` with the full texts (merged from three parts and decoded 2026-12-15). Both came from the workstation's copy of the runs, which lacks each condition's `config.yaml` and `run_config.json`, and any `_smoke` folder. **Next time, copy whole condition folders** (or run `./ck report` where the runs were made) |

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
- **The GPU is shared** with other jobs; that is normal. E013 runs 4 conditions at a time on one GPU, and
  each holds a copy of the 4B model, about 10 GB with its KV.
- **Background reading:**
  - the pre-registration in `experiments/E013-*/README.md`;
  - [research/decisions/0011](research/decisions/0011-after-g12-timing-on-mathverse.md), which explains why
    this round runs it.

---

> **G14's round is done.** Steps 0–3 below are kept for reference. Do not run them again: `./ck run E013`
> would only find every condition finished.

## Step 0: sync, install, check (about 20 minutes)

```bash
cd <repo>                                        # <home>/Research/ICML2027/cuekeep-code
git stash push -u -m "server-local-$(date +%F)"  # only if `git pull` complains about local changes; `git stash pop` brings them back
git pull
git log -1 --oneline                             # the commit named in the laptop's message
uv sync                                          # the whole env: torch 2.11.0+cu130 (was 2.15.0+cu132), transformers 5.23.0, ...
./ck check                                       # tests, then a dry run of E010-E013 on the tiny model, on CUDA
```

**New this round: torch 2.11.0 with CUDA 13.0** (was 2.15.0 with CUDA 13.2). `uv sync` swaps it in; the wheel
brings its own CUDA 13.0 runtime, so the driver must support CUDA 13.0 (`nvidia-smi` shows "CUDA Version:
13.0" or higher).

`./ck check` prints:
- the commit, the torch version (expect `2.11.0+cu130`), whether CUDA is there, and the GPU memory in use;
- then the tests (expect about 140 passed);
- then `DRY RUN OK: E010, E011, E012, E013`, and `CHECK OK` at the end.

Our real jobs need about 35–45 GB free on one GPU. The dry run writes to a temp folder, never to `runs/`.

- **Any failure: stop and report.** Paste the output.
- **One test may skip:** `test_bf16_hook_exact_where_nothing_is_hidden` skips if generation is not
  bitwise repeatable on the GPU. Report the skip, then continue.

## Step 1: smoke check on the real model (about 10 minutes)

E013 has a new part (amendment 1): a trace that hits the 8,192-token cap is closed with Qwen's stop phrase
("Considering the limited time by the user, ...", then `</think>`) and answered within 1,024 more tokens.
The dry run only checks the mechanics on a tiny random model. This step checks, on the real model, that the
answers after the forced close can be parsed.

```bash
./ck smoke E013 --gpus 0
```

- **What it does.** It runs `img-f0` and `fastv33` on 3 problems with a 768-token cap, so every trace is
  cut and closed by force. It prints a table of the forced answers.
- **Where it writes.** Its runs go to `runs/E013-mathverse-image-cutoff-timing/_smoke/`, not to the real
  condition folders. Running it again starts it over.
- **It ends with `SMOKE OK`:** go on to step 2.
- **It ends with `SMOKE FAILED`:** do not start step 2. Run `./ck report E013` and send it. The report
  includes the smoke table and the forced texts.

## Step 2: G14, MathVerse image cutoff (about 7–9 h)

**Question.** When does the reasoning need the image? If the image is hidden from part-way through the
trace, does the answer change?

**Design.**
- **Problems.** The 83 MathVerse Vision Dominant problems that G11's full run finished, with exactly G11's
  prompts and settings: greedy, 8,192-token cap.
  - The problems, prompts, reference answers and trace lengths are read from G11's run folders here:
    `runs/E010-no-image-control/20261127-131231-vd-full`, and `20261127-202754-vo-full` for Vision Only.
- **Conditions,** seven in all:
  - `full`: a rerun, with per-step logs;
  - `img-f0`, `img-f25`, `img-f50`, `img-f75`: the whole image hidden from 0, 25, 50 or 75 % of G11's
    trace length on;
  - `fastv33`: FastV, rerun with saved traces;
  - `vo-img-f0`: Vision Only (85 problems), image hidden from the start.
- **Per-step logs.** Every condition logs DSTP's score, the attention on the image and the entropy at
  layers 1, 18 and 35, in `steps.jsonl.gz`. **Keep those files.**

```bash
./ck run E013 --gpus 0
```

- **What it does.** It runs the seven conditions 4 at a time, then the analysis, which includes the loop
  check over E013's and G11's capped traces. It runs in the background, so you can log out.
- **Progress:** `./ck status E013`. Each condition shows items done out of 83, or 85 for `vo-img-f0`.
- **After about 20 minutes, check** with `./ck log E013 full` that items are coming in. Report early if:
  - a condition shows `failed`;
  - or the log says `tokens.jsonl.gz not found`. G11's token ids are missing: the run still works, but say so.
- **Capped traces** show `(hit cap); forced close: right/wrong, N tokens` in the log, for example
  `./ck log E013 fastv33`. This is expected: such a trace is answered after the forced close and counted
  separately. Nothing to do.
- **If it stops** (failure, `./ck stop E013`, machine restart): run `./ck run E013 --gpus 0` again. It resumes.
- **At the end:** `./ck status E013` shows the verdict line. The tables are in
  `runs/E013-mathverse-image-cutoff-timing/analysis/analysis.md`, and `./ck analyze E013` prints them again.

## Step 3: report

```bash
./ck report E013
```

This writes one file, `report-<date>-<time>.txt`, and prints its readable part. **Paste the whole file**
back to the laptop. It may be a few MB, because it brings back E013's full texts; upload it as a file. It
contains:
- the smoke check's table (step 1);
- the status tables, the analysis tables and the `gate/*` values;
- the run folders (results, configs, logs, meta, full texts), but not the token ids or step logs, which stay
  here;
- the loop check's list of capped traces (`analysis/loops.jsonl`);
- the last lines of the log of anything that failed or stopped;
- the size of the `.gz` files, which sizes the next analyses;
- `git status`, `git diff --stat`, and the full `git diff` of any local change.

Add a short note with anything you changed or worked around. Elapsed times and the hit-cap rates are
already in the report.

---

## After this round (on the laptop, not here)

The laptop records G14, ticks the progress table above and updates `research/results.md`. The human then
decides the direction. The next analyses run here, over the `.gz` files:
- **DSTP's detector** (roadmap C), from E013's step logs;
- **attention vs causal reliance per decoding step** (G8/G9, E007).
