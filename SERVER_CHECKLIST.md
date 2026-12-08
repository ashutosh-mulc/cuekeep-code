# Server checklist (GPU agent)

Rewritten 2026-12-03; commands changed to `./ck` on 2026-12-08; progress updated 2026-12-08.

**Nothing to run now.** G12 (E011) already ran on 2026-11-27, and twice more on 2026-12-07. All three give
`no_gap`, recorded as a failed gate on 2026-12-08. G13 (E012) is held until the human decides the framing.
**Do not rerun E011 or E012.** The next experiment will be added here once it is pre-registered and tested
on the laptop.

Read this file before doing anything on the server.
- **How `./ck` works, and what to do when something fails:** [RUNNING.md](RUNNING.md).
- **All results so far:** [research/results.md](research/results.md).
- **The plan after this round:** [research/roadmap.md](research/roadmap.md).

## Progress

The laptop ticks these from the decoded reports; the server cannot push, so it does not tick them.
Legend: ☑ done · ☐ to do · ~ ran, not decided · ✗ dropped.

### This round (G12, then G13)

| | Step | Status |
|---|---|---|
| ☐ | Step 0: `git pull`, `uv sync`, `./ck check` | Not needed now. Do it once before the next real experiment; it runs no real experiment |
| ☑ | Step 1a: build the chart pairs | Done; the digest matched the laptop |
| ☑ | Step 1b: G12's four conditions and its analysis | Done 2026-11-27 (`20261127-194228-*`, `20261127-201548-fastv-matched`); `no_gap`. **Do not rerun** |
| ☐ | Step 2: G13 (E012) | **Held**: G12 did not pass. Waits on the human's framing decision |
| ☑ | Step 3: report | The E011 run folders arrived on 2026-12-08 (`encode_dir.sh`) |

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
| ☑ | G12 | E011, two repeats of the same config | 2026-12-07 | `runs/E011-counterfactual-chart-pairs/20261207-105647-*`, `20261207-121534-*`, `20261207-181029-fastv-matched` | same verdict; not needed |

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
  - E012 needs G12. `./ck run E012` accepts it when `runs/E011-.../analysis/` computed `gate/pass: true`,
    and records that in each run.
- **Keep every `.gz` file.** Each condition writes `outputs.jsonl.gz`, `tokens.jsonl.gz` and `steps.jsonl.gz`
  (full texts, token ids, per-step logs).
  - They are too big to send, and the report leaves them out.
  - The next analysis (DSTP's detector, from E012's per-step logs) will run on them here.
- **The GPU is shared** with other jobs; that is normal. Several of our conditions share one GPU (`jobs` in
  each config: 3 for E011, 4 for E012), and each holds a copy of the 4B model, about 10 GB with its KV.
- **Background reading:**
  - the pre-registrations in `experiments/E011-*/README.md` and `experiments/E012-*/README.md`;
  - [research/experiment_design_gates_v3.md](research/experiment_design_gates_v3.md).

---

## Step 0: sync, install, check (about 20 minutes)

```bash
cd <repo>                                        # /group-volume/a.mulchandan/Research/ICML2027/cuekeep-code
git stash push -u -m "server-local-$(date +%F)"  # only if `git pull` complains about local changes; `git stash pop` brings them back
git pull
git log -1 --oneline                             # the commit named in the laptop's message
uv sync                                          # the whole env: torch 2.15.0+cu132, transformers 5.23.0, matplotlib 3.10.7, ...
./ck check                                       # tests, then a dry run of E011 + E012 on the tiny model, on CUDA
```

`./ck check` prints:
- the commit, the torch version, whether CUDA is there, and the GPU memory in use;
- then the tests (expect about 120 passed);
- then `DRY RUN OK: E011, E012`, and `CHECK OK` at the end.

Our real jobs need about 35–45 GB free on one GPU. The dry run writes to a temp folder, never to `runs/`.

- **Any failure: stop and report.** Paste the output.
- **One test may skip:** `test_bf16_hook_exact_where_nothing_is_hidden` skips if generation is not
  bitwise repeatable on the GPU. Report the skip, then continue.

## Step 1: G12, counterfactual chart pairs (done 2026-11-27; do not rerun)

**Question.** When accuracy on single images looks fine, does pruning still miss an edit that flips the
answer?

**Design.** 100 synthetic bar-chart pairs, 200 images in all. Each pair is the same chart with one value
changed, so that the gold answer flips. Conditions:
- `full`;
- `fastv33`: FastV keeping 33 % of the image tokens;
- `dstp`: FastV plus DSTP's trigger;
- `fastv-matched`: FastV at the budget DSTP actually used. This is the control that tells whether DSTP's
  gain comes from its trigger or just from extra tokens.

**1a. Build the pairs.** This takes about a minute. If the folder already exists, the script reuses it
and still checks the digest.

```bash
python scripts/make_pairs.py --out data/chart_pairs/synthetic-v1 --n 100 --seed 20261126 \
    --expect-sha e4d79f6e6ab54cff64b643692622516fa8bbbee0d23a32bbb35078e2d4378ec0
cat data/chart_pairs/synthetic-v1/manifest.json
```

A digest warning is **not** an error: fonts render differently across machines. Report it with the
matplotlib and FreeType versions it prints, and continue.

**1b. Run G12:**

```bash
./ck run E011 --gpus 0
```

- **What it does.**
  1. `full`, `fastv33` and `dstp` run 3 at a time (about 3 h).
  2. `fastv-matched` starts by itself when `dstp` has finished (about 3 h more).
  3. Then the gate analysis runs.

  It runs in the background, so you can log out.
- **Progress:** `./ck status E011`. Each condition shows items done out of 200.
- **After about 20 minutes, check** with `./ck log E011 full` that items are coming in. Report early if:
  - every item says `hit cap`;
  - or a condition shows `failed`.
- **If it stops** (failure, `./ck stop E011`, machine restart): run `./ck run E011 --gpus 0` again. It resumes.
- **At the end:** `./ck status E011` shows the verdict line. The tables are in
  `runs/E011-counterfactual-chart-pairs/analysis/analysis.md`, and `./ck analyze E011` prints them again.
- **Truncation.** If any condition hits the 8,192 cap on more than 15 % of images, say so in the report.
  It was a problem on MathVerse. The hit-cap rate is in the tables.

## Step 2: G13, evidence-mask timing (held: G12 did not pass)

**Run this only if step 1 printed `gate/pass: true`.** If its verdict is `no_gap`, stop and report; the
human decides what comes next. (`./ck run E012` refuses to start without a passing G12 analysis anyway.)

**Question.** If the key evidence (the edited bar) disappears partway through the reasoning, does the
answer change? Is the dependence front-loaded, or spread over the trace?

**Design.**
- **Items.** The first 30 pairs that `full` answers right on both images, using the edited image.
- **Conditions.** The key region, or a random region of the same shape, is masked from 0, 25, 50 or 75 %
  of the trace, plus a `full` rerun: 9 conditions × 30 items.
- **Per-step logs.** The runs also log DSTP's detection score, the attention on the key region and the
  entropy at layers 1, 18 and 35, in `steps.jsonl.gz`. **Keep those files.**

```bash
./ck run E012 --gpus 0
```

- **Inputs.** It takes its items from step 1's `full` run (`runs/E011-counterfactual-chart-pairs/full`).
  It runs 4 conditions at a time, then the analysis.
- **Fewer items.** If fewer than 30 pairs qualify, all that do are used, and the run summaries say so
  (`note`). Report the number.

## Step 3: report

```bash
./ck report E011 E012
```

This writes one file, `report-<date>-<time>.txt`, and prints its readable part. **Paste the whole file**
back to the laptop. It contains:
- the status tables, the analysis tables and the `gate/*` values for each gate;
- the run folders (results, configs, logs, meta), but not the `.gz` files, which stay here;
- the last lines of the log of anything that failed or stopped;
- the size of the `.gz` per-step logs, which sizes the next round;
- `git status`, `git diff --stat`, and the full `git diff` of any local change.

Add a short note with anything else you noticed:
- the pairs digest (whether it matched), and the number of G13 items if fewer than 30;
- anything you changed or worked around.

Elapsed times and the hit-cap rates are already in the report.

---

## After this round (on the laptop, not here)

The laptop records G12 and G13, ticks the progress table above and updates `research/results.md`. The
next experiments are listed in [research/roadmap.md](research/roadmap.md), and none of them is ready for
the server yet:
- **DSTP's detector.** It will run an analysis over the `.gz` step logs kept here.
- **Attention vs causal reliance per decoding step** (G8/G9, E007).
