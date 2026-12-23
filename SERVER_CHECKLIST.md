# Server checklist (GPU agent)

Rewritten 2026-12-03; commands changed to `./ck` on 2026-12-08; G14's round done on 2026-12-08 and recorded
on 2026-12-14; G15 (E014) added 2026-12-15; G16 (E015) added 2026-12-17; the "where vs what" gates G17–G21
(E016–E020) added 2026-12-17.

**Next round, in this order** ([decisions/0016](research/decisions/0016-protect-the-opening.md)). E014 to E018 have
run. E020 and E022 are not run, and the E010 and E011 DSTP reruns are replaced by E025.

**Now, on idle GPU time:** E027 ([README](experiments/E027-position-ids-after-fastv-original-vs-renumbered/README.md)),
a finding study without gates. It does not wait for any step below and can run beside E024.

| | Step | Time |
|---|---|---|
| ☐ | `git pull`, `uv sync`, then `./ck dryrun E027` | minutes |
| ☐ | `./ck smoke E027 --gpus 1` (downloads GLM-4.1V Thinking and Base, about 20 GB each) | under an hour |
| ☐ | `./ck run E027 --gpus 1`, then `./ck report E027`. RefCOCO and TextVQA first, MathVerse last | a few hours, then about a day |

E027's smoke: if only `gb-` rows fail to parse (GLM Base may not follow the prompt), start the run anyway and send the
report. If anything else fails, do not start. About 22 GB per GLM condition and 10 GB per 4B condition. If you stop
the run early, do `./ck analyze E027` before the report.

| | Step | Time |
|---|---|---|
| ☐ | 0: `git pull`, `uv sync`, `./ck check`. If git refuses the pull, see the commands below | |
| ☐ | 1: rescore the finished MathVerse runs, on the machines that hold them (no GPU). Commands below | minutes |
| ☐ | 2: `./ck run E023 --gpus 0`: rerun noise. Same weights as E016 (a download error means the cache lacks them) | 3 h |
| ☐ | 3: `./ck smoke E024 --gpus 0`, then `./ck run E024 --gpus 0`: whole image for 256 steps, then FastV | 9 h |
| ☐ | 4: `./ck smoke E019 --gpus 0`, then `./ck run E019 --gpus 0`: DivPrune and Downsample | 1 to 2 h |
| ☐ | 5: where E013 ran: `./ck run E015 --only dstp --fresh dstp --gpus 0`. To resume after a stop, leave out `--fresh dstp` | 2 h |
| ☐ | 6: `./ck smoke E025 --gpus 0`, then `./ck run E025 --gpus 0`: the main run. Starts only if E024 passed. If it failed, use the command in E025's README | 40 h |
| ☐ | 7: `./ck smoke E026 --gpus 0`, then `./ck run E026 --gpus 0`: the 8B model (downloads about 18 GB) | 20 h |
| ☐ | 8: where E013 ran: `./ck run E021 --gpus 0`: early image cutoffs. First to drop if time is short | 5 h |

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

- Each `analysis.md` must end with `MathVerse scorer version 3` and must not say **Not rescored**. If it does, the
  run folder there lacks `outputs.jsonl.gz`: report it.
- After each later step: `./ck report <E###>`, and paste the file back.
- A smoke that ends with `SMOKE FAILED`: do not start that run. Send the report.
- Steps 2 to 5 can share the GPU if memory allows: about 10 GB per 4B condition and about 20 GB per 8B condition.
  The times do not include the step logs added for E024 to E026, which slow each step somewhat.
- Every new DSTP row must carry `"dstp_reselect": "per_set"` and `"dstp_apply_from": "next"`.

Read this file before doing anything on the server.
- **How `./ck` works, and what to do when something fails:** [RUNNING.md](RUNNING.md).
- **All results so far:** [research/results.md](research/results.md).
- **The plan after this round:** [research/roadmap.md](research/roadmap.md).

## Progress

The laptop ticks these from the decoded reports; the server cannot push, so it does not tick them.
Legend: ☑ done · ☐ to do · ~ ran, not decided · ✗ dropped.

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
