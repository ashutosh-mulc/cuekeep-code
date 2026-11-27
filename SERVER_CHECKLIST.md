# Server checklist (GPU agent)

Rewritten 2026-11-26 for the go/no-go gates G11–G13. Read this before doing anything on the server.

## How this works

- **The server cannot push to git.** The code comes from the laptop by `git pull`. Changing files here is
  fine (nothing checks for a clean tree; runs just record `git_dirty`), but the changes never reach the
  repo, so **say in the report what you changed** (`git diff --stat`, and the diff for code changes).
- **If something fails,** a local fix to get unblocked is fine: report the error, the log and the fix, and
  carry on with the steps that do not depend on it.
- **Report back** by encoding the run folders: `encode_dir.sh <runs/...> > out.txt`. It keeps `.json`,
  `.jsonl`, `.yaml` and `.log`. Each run also writes `outputs.jsonl.gz`, `tokens.jsonl.gz` and
  `steps.jsonl.gz` (full traces and per-step logs); these stay on the server, so do not delete them.
  Paste the encoding with a short status: what ran, each gate's `analysis.md`, and anything unexpected.
- **Gate decisions are recorded on the laptop** from the report. A G12 pass here is passed to step 3 with
  `--override-gates`, so the ledger here does not need editing.
- **The GPU is shared** with other jobs; that is normal. Several of our jobs share one GPU (`--jobs`), each
  holding a copy of the 4B model (about 10 GB with its KV).
- **Background:**
  - [research/experiment_design_gates_v3.md](research/experiment_design_gates_v3.md) and
    [research/decisions/0008](research/decisions/0008-pruning-faithfulness-gates.md);
  - the pre-registrations in `experiments/E010-*`, `E011-*` and `E012-*/README.md`.
  - The earlier paging gates are paused (decisions/0007); do not run them.

---

## Step 0: sync, install, tests, data (about 20 minutes)

```bash
cd <repo>                                        # /group-volume/a.mulchandan/Research/ICML2027/cuekeep-code
git stash push -u -m "server-local-$(date +%F)"  # only if `git pull` complains about local changes; `git stash pop` brings them back
git pull
git log -1 --oneline                             # the commit named in the laptop's message
uv sync                                          # the whole env: torch 2.15.0+cu132, transformers 5.23.0, matplotlib 3.10.7, ...
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect 2.15.0+cu132 True
pytest -q                                        # expect: 113 passed (the CUDA tests included)
python -c "from datasets import load_dataset; print(len(load_dataset('AI4Math/MathVerse', 'testmini', split='testmini')))"   # expect 3940
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv   # 4 of our jobs need about 45 GB free on one GPU
```

- **Any failure: stop and report.**
- **One test may skip:** `test_bf16_hook_exact_where_nothing_is_hidden` skips if generation is not
  bitwise repeatable on the GPU. Report the skip, then continue.

CUDA dry run of the condition runner on the tiny model (about 3 minutes). It writes runs with the tiny
model, and the gate analysis ignores those:

```bash
python -m cuekeep.testing.tiny_qwen3vl /tmp/cuekeep_tiny
python scripts/make_pairs.py --out /tmp/cuekeep_pairs_dry --n 3 --seed 5 --size 352 288
python scripts/run_conditions.py experiments/E011-counterfactual-chart-pairs/config.gate.yaml --jobs 3 \
    --tag-prefix cuda-dryrun- --set model.id=/tmp/cuekeep_tiny --set pairs_dir=/tmp/cuekeep_pairs_dry \
    --set n_pairs=3 --set pairs_expected_sha256=null --set model.max_new_tokens=16      # expect "failed: none"
```

## Step 1: G11, Vision Dominant arm (the deciding arm; about 6 h with 4 jobs)

```bash
GPUS=0 SCRIPT=scripts/run_conditions.py bash scripts/launch.sh experiments/E010-no-image-control/config.gate.yaml \
    --jobs 4 --tag-prefix vd- --set dataset.version=vision_dominant
```

- **Conditions.** This runs `full`, `fastv33`, `dstp` and `blank` on 100 dev problems, each in its own
  process and run directory (`runs/E010-no-image-control/<ts>-vd-<condition>/`).
- **Progress.** The driver log is the `launch.sh` log; it prints a line as each condition finishes and
  `[conditions] done` at the end. Per-condition logs are in `runs/E010-no-image-control/_launch/`.
- **Check after about 20 minutes** that each `results.jsonl` is growing. Report early if every row has
  `hit_cap: true` or `think_closed: false`, or if a log shows an error.
- **Second GPU.** If one is free, start step 2 on it (`GPUS=1`) instead of waiting.

## Step 2: G12, counterfactual chart pairs (about 3 h, then about 3 h)

```bash
python scripts/make_pairs.py --out data/chart_pairs/synthetic-v1 --n 100 --seed 20261126 \
    --expect-sha e4d79f6e6ab54cff64b643692622516fa8bbbee0d23a32bbb35078e2d4378ec0
GPUS=0 SCRIPT=scripts/run_conditions.py bash scripts/launch.sh experiments/E011-counterfactual-chart-pairs/config.gate.yaml --jobs 3
```

- **Pairs.** A digest warning from `make_pairs.py` is not an error. Report it with the matplotlib and
  FreeType versions it prints.
- **Conditions.** The launch runs `full`, `fastv33` and `dstp`.
- **When `dstp` has finished,** run FastV at DSTP's measured budget, naming the `dstp` run directory:

```bash
GPUS=0 SCRIPT=scripts/run_conditions.py bash scripts/launch.sh experiments/E011-counterfactual-chart-pairs/config.gate.yaml \
    --conditions fastv-matched --jobs 1 \
    --set conditions.fastv-matched.keep_ratio_from_run=runs/E011-counterfactual-chart-pairs/<ts>-dstp
python scripts/analyze_gates.py experiments/E011-counterfactual-chart-pairs/config.gate.yaml
```

The analysis prints the table and `gate/*`, and writes `runs/E011-counterfactual-chart-pairs/<ts>-analysis/`.

## Step 3: G13, only if step 2 printed `gate/pass: true` (about 1 h with 4 jobs)

The ledger here still shows G12 as pending, so name the evidence in the override:

```bash
GPUS=0 SCRIPT=scripts/run_conditions.py bash scripts/launch.sh experiments/E012-evidence-mask-timing/config.gate.yaml \
    --jobs 4 --set source_run=runs/E011-counterfactual-chart-pairs/<ts>-full \
    --override-gates "G12 computed gate/pass true in runs/E011-counterfactual-chart-pairs/<ts>-analysis; ledger updated on the laptop"
python scripts/analyze_gates.py experiments/E012-evidence-mask-timing/config.gate.yaml
```

- **If step 2's verdict is `no_gap`, do not run step 3.** Report; the human decides.
- **Fewer items.** If fewer than 30 pairs qualified, the run summaries say so (`note`). Report it.

## Step 4: G11, Vision Only arm (continuity with the earlier run; about 6 h)

Run it when steps 1–3 are done, or in parallel on a second GPU:

```bash
GPUS=0 SCRIPT=scripts/run_conditions.py bash scripts/launch.sh experiments/E010-no-image-control/config.gate.yaml \
    --jobs 4 --tag-prefix vo- --set dataset.version=vision_only
```

Then, once both arms have finished (or with only the vd arm, if step 4 was not run):

```bash
python scripts/analyze_gates.py experiments/E010-no-image-control/config.gate.yaml
```

## Step 5: report

Encode and paste `runs/E010-no-image-control`, `runs/E011-counterfactual-chart-pairs` and
`runs/E012-evidence-mask-timing`. Include in the status:

- **Gate results:** each gate's `analysis.md`, which holds the tables and the verdict lines, and its
  `gate/*` JSON;
- **Pairs:** `cat data/chart_pairs/synthetic-v1/manifest.json`, and whether the digest matched;
- **Truncation:** the hit-cap rate per condition, which is in the tables;
- **Elapsed time:** wall-clock per step, so the laptop can recompute costs;
- **Failures:** anything that failed, with its log.
- **Local changes:** `git status --short` and `git diff --stat` (and the diff of any code you changed).

---

## Not in this session

| Gate | Experiment | Why |
|---|---|---|
| G2–G5, G7 | E001, E003–E006 | Paused (decisions/0007) |
| G6 | E002 | Not needed by G11–G13; the human decides when |
| G8, G9 | E007 (not built) | Deferred (decisions/0008) |
| G10 | E008 (not built) | Superseded by G13 |
