# Running experiments: `./ck`

Everything on the server goes through one command, `./ck`, run from the repo root. It uses the repo's
`.venv` (made by `uv sync`) by itself.

```bash
./ck check                  # after every git pull: tests + a dry run of E011 and E012 on a tiny model
./ck run E011 --gpus 0      # start all of E011 in the background; run it again to resume
./ck status                 # what is done / running / stopped / failed, with item counts
./ck log E011 dstp          # follow one condition's log (Ctrl-C stops following, not the run)
./ck stop E011              # stop it; finished items are kept
./ck report E011 E012       # one text file to paste back to the laptop
./ck smoke E013 --gpus 0    # before a long run: a few items on the real model (if the config has a smoke block)
```

`./ck -h` and `./ck run -h` list every option.

## Where things go

Each condition has one folder with a fixed name, whatever happens:

```
runs/E011-counterfactual-chart-pairs/
    full/  fastv33/  dstp/  fastv-matched/     one folder per condition
        run.log           everything the run printed, every attempt appended
        results.jsonl     one row per finished item (the row's `attempt` says which attempt ran it)
        meta.json         status (running / ok / failed / stopped), and each attempt: commit, start, end, error
        config.yaml       the exact config
        run_config.json   model, revision, image settings, item count
        summary.json      written when the condition finishes
        *.jsonl.gz        full texts, token ids, per-step logs (stay on the server, unless the config lists them under report.include_gz)
    analysis/             the gate verdict: analysis.md, summary.json (gate/*), runs_used.json
    _scheduler.log        what ./ck run did: starts, finishes, failures
    _smoke/               ./ck smoke: SMOKE.md and its own runs (wiped on each smoke; never used by the analysis)
```

`./ck smoke` checks on the real model what the tiny model cannot. For E013, it checks that the forced close of
a capped trace gives a parseable answer. The config's `smoke` block sets the conditions, a few items, the
overrides, and the values every row must have. It ends with `SMOKE OK` (start the run) or `SMOKE FAILED`
(do not; send `./ck report`, which includes `_smoke/`).

## When something fails

1. `./ck status` shows which condition failed and the first line of the error.
2. `./ck log E011 dstp` shows the full traceback, at the end of that condition's log.
3. Fix it, or note it for the laptop, then run **the same command again**: `./ck run E011 --gpus 0`.
   - Finished conditions are skipped.
   - A condition that failed or was stopped resumes at the first unfinished item, in the same folder.
   - Nothing is lost and no new folders appear.

Two safety checks can stop a run, each with a message that says what to do:
- **The config changed** since the condition started (for example a different `--set`). A resumed run must
  not mix two configs, so it refuses. Either run it with the original settings, or start that condition
  over with `--fresh dstp`. The old folder is kept as `dstp.old-<time>`.
- **The folder is in use** by another live process: two copies of one condition never run at once.

A local code change does not stop anything. Each attempt records the commit and whether the checkout had
local changes; `./ck report` includes `git diff`.

## How a run proceeds

One experiment has one scheduler per `--prefix`. A second `./ck run` of the same experiment is accepted only with
another prefix (other folders), as for G11's two arms (`--prefix vd-`, `--prefix vo-`). `./ck stop` stops all of
them.

`./ck run E011` reads `experiments/E011-*/config.gate.yaml`:

- `run_conditions`: what to run.
- `jobs`: how many at a time on the GPU.
- `after`: order, e.g. `fastv-matched` waits for `dstp`, because it needs DSTP's measured budget.

The first condition starts alone. The others start once it has loaded the model, so parallel jobs never
download the same files at the same time. When all are done, the gate analysis runs and prints the verdict.

Gates: E012 requires G12. The ledger (`experiments/gates.yaml`) is only updated on the laptop. On the server,
`./ck` therefore accepts G12 when `runs/E011-.../analysis/` computed `gate/pass: true`, and records that in
every run's config. Otherwise it stops, unless you give `--override-gates "reason"`.

## Code map, for debugging

| Step | File |
|---|---|
| `./ck` → scheduler, status, report | [src/cuekeep/cli.py](src/cuekeep/cli.py) |
| one condition in one process (`ck worker`) → the experiment's items | `experiments/E0xx-*/run.py` |
| the generation loop, resume, the output files | [src/cuekeep/conditions/runner.py](src/cuekeep/conditions/runner.py) |
| the masks (FastV, DSTP, region masks) | [src/cuekeep/conditions/masking.py](src/cuekeep/conditions/masking.py) |
| run folders, attempts, locks | [src/cuekeep/tracking/run.py](src/cuekeep/tracking/run.py) |
| crash-safe record files | [src/cuekeep/tracking/records.py](src/cuekeep/tracking/records.py) |
| gate verdicts | [src/cuekeep/eval/gate_analysis.py](src/cuekeep/eval/gate_analysis.py) |

## Older runs

Runs from before `./ck` (up to E010) have timestamped folders such as `runs/E010-.../20261127-131231-vd-full/`.
They stay as they are. `./ck status` counts them but does not list them; `./ck analyze E010 --runs <folders>`
still analyses them. The single-run experiments E000–E005 still use `python scripts/run.py <config>`.
