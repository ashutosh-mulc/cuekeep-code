# 0010: One command (`./ck`) and fixed, resumable run folders

- **Date:** 2026-12-08
- **Status:** accepted (asked for by the human)

## Context
The human runs the server by hand from SERVER_CHECKLIST.md. Running it had become slow and error-prone:
- **Long commands.** A G12 launch was
  `GPUS=0 SCRIPT=scripts/run_conditions.py bash scripts/launch.sh <config> --jobs 3`. Later steps needed
  timestamped paths copied by hand (`keep_ratio_from_run=runs/E011-.../<ts>-dstp`, `source_run=.../<ts>-full`).
- **No resume.** Every launch made new timestamped folders, so a crash at item 180 of 200 meant starting over.
  - On 2026-11-27, three E010 launches hung while four jobs downloaded the model at once.
  - They left 12 dead folders whose `status` still says `running`.
- **No record of which run counts.** E003 has six runs of the same config and no record of which one was
  meant to count (Q24).
- **Analysis could pick the wrong run.** It took the latest finished run per condition, so a half-finished
  newer run could be chosen.
- **Logs were split.** They sat in `_launch/`, under a different timestamp from the run folder.
- **Reporting took several manual steps:** `encode_dir.sh` per experiment, then pasting `analysis.md`,
  `git diff`, the sizes and the failures by hand.

## Decision
- **One command.** `./ck` (`src/cuekeep/cli.py`) with `check`, `run`, `status`, `log`, `stop`, `analyze`,
  `report` and `dryrun`. [RUNNING.md](../../RUNNING.md) is the walkthrough.
- **Fixed folders.** Each condition has one folder, `runs/<E###>/<condition>/`. A rerun of the same command
  reopens it:
  - finished items in `results.jsonl` are kept, and the rest run;
  - `meta.json` lists the attempts, each with its commit and any local changes;
  - each row records its `attempt`;
  - one `run.log` holds every attempt.
- **Crash-safe writes.** Per item, the `.gz` records are written first and the `results.jsonl` row last; the
  row marks the item as done. Each `.gz` record is its own gzip member. On resume, a half-written tail is
  trimmed (`cuekeep/tracking/records.py`).
- **No mixing.**
  - A resumed condition must have the same config. Otherwise it refuses, and `--fresh` moves the old folder
    to `<name>.old-<time>`; nothing is deleted.
  - A lock file stops two processes from running the same folder.
  - Only one `./ck run` scheduler runs per experiment.
- **Order in the config.**
  - `after:` sets dependencies (`fastv-matched` after `dstp`); sibling runs are named, not timestamped
    (`keep_ratio_from_run: dstp`, `source_run: runs/E011-.../full`).
  - `jobs:` sets the parallelism.
  - The first job starts alone until the model is loaded.
  - The gate analysis runs when every condition has finished and writes `runs/<E###>/analysis/`.
- **Gates on the server.** A gate still pending in the ledger counts as passed when its experiment's analysis
  here computed `gate/pass: true`. The run records this in its config. Before, the checklist told the server
  to pass `--override-gates` by hand in exactly that case. The ledger is still written only on the laptop.
- **One report file.** `./ck report` writes one file in the `encode_dir.sh` format, so decode-dir reads it.
  It holds a readable header, the run folders without the `.gz` files, the failed logs, the `.gz` sizes and
  `git diff`.
- **Tests and dry runs stay out of `runs/`.**
  - `./ck dryrun` runs every condition on the tiny model in a temp folder (`CUEKEEP_RUNS`), then runs again
    to check that resume finds everything finished.
  - `./ck check` (tests + dry run) is step 0 on the server.
  - Tests set `CUEKEEP_RUNS` to a temp folder.

## Consequences
- `scripts/run_conditions.py` is gone; `scripts/analyze_gates.py` calls `./ck analyze`.
- Single-run experiments (E000–E005) still use `scripts/run.py` with timestamped folders.
- Old timestamped runs (E010 and earlier) stay as they are. `./ck analyze --runs` still reads them, and it
  reproduces G11's verdict (+15 [5, 25], `image_matters`).
- What it does not cover: the resume is per item. An item interrupted mid-generation is redone from its
  start. A code fix applied between attempts is recorded, not prevented.
