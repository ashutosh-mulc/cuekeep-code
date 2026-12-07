# Server checklist (GPU agent)

Rewritten 2026-12-03; progress updated 2026-12-07. This round runs **G12 (E011), then G13 (E012)**. Read
this file before doing anything on the server.
- **All results so far:** [research/results.md](research/results.md).
- **The plan after this round:** [research/roadmap.md](research/roadmap.md).

## Progress

The laptop ticks these from the decoded reports; the server cannot push, so it does not tick them.
Legend: ☑ done · ☐ to do · ~ ran, not decided · ✗ dropped.

### This round (about 7 h wall-clock on one shared H100, plus about 20 minutes of setup)

| | Step | Status |
|---|---|---|
| ☐ | Step 0: `git pull`, `uv sync`, `pytest -q`, CUDA dry run | **Next** |
| ☐ | Step 1a: build the chart pairs | |
| ☐ | Step 1b: G12, `full` + `fastv33` + `dstp` (about 3 h) | |
| ☐ | Step 1c: G12, `fastv-matched` (about 3 h) | |
| ☐ | Step 1d: G12 analysis | |
| ☐ | Step 2: G13 (about 1 h), only if G12 prints `gate/pass: true` | |
| ☐ | Step 3: report (encode E011 and E012) | |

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

### Not run

| | Gate | Experiment | Why |
|---|---|---|---|
| ✗ | G2, G4, G6, G7 | E001, E004, E002, E006 (paging, full-model reference) | Dropped ([decisions/0009](research/decisions/0009-drop-paging-focus-attention-and-dstp.md)). Do not run |
| ✗ | G5, round 1 | E005 | Dropped with the paging work |
| — | G8–G10 | E007, E008 | Not built; nothing to run

## How this works

- **The server cannot push to git.** The code comes from the laptop by `git pull`.
  - Changing files here is fine: nothing checks for a clean tree, and runs record `git_dirty`.
  - The changes never reach the repo, so **say in the report what you changed**: `git diff --stat`, and
    the diff for any code change.
- **If something fails,** a local fix to get unblocked is fine. Report the error, the log and the fix, and
  carry on with the steps that do not depend on it.
- **Gate decisions are recorded on the laptop** from your report. You do not edit `experiments/gates.yaml`.
  A G12 pass here goes to step 2 through `--override-gates`.
- **Keep every `.gz` file.** Each run writes `outputs.jsonl.gz`, `tokens.jsonl.gz` and `steps.jsonl.gz`
  (full texts, token ids, per-step logs). They are too big to send, and the next analysis (DSTP's detector,
  from E012's per-step logs) will run on them here.
- **The GPU is shared** with other jobs; that is normal. Several of our jobs share one GPU (`--jobs`), and
  each holds a copy of the 4B model, about 10 GB with its KV.
- **Background reading:**
  - the pre-registrations in `experiments/E011-*/README.md` and `experiments/E012-*/README.md`;
  - [research/experiment_design_gates_v3.md](research/experiment_design_gates_v3.md).

---

## Step 0: sync, install, tests (about 20 minutes)

```bash
cd <repo>                                        # /group-volume/a.mulchandan/Research/ICML2027/cuekeep-code
git stash push -u -m "server-local-$(date +%F)"  # only if `git pull` complains about local changes; `git stash pop` brings them back
git pull
git log -1 --oneline                             # the commit named in the laptop's message
uv sync                                          # the whole env: torch 2.15.0+cu132, transformers 5.23.0, matplotlib 3.10.7, ...
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect 2.15.0+cu132 True
pytest -q                                        # expect: 113 passed (the CUDA tests included)
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv   # 3-4 of our jobs need about 35-45 GB free on one GPU
```

- **Any failure: stop and report.**
- **One test may skip:** `test_bf16_hook_exact_where_nothing_is_hidden` skips if generation is not
  bitwise repeatable on the GPU. Report the skip, then continue.

Next, a CUDA dry run of the condition runner on the tiny model (about 3 minutes). It writes runs tagged
`cuda-dryrun-`, which the gate analysis ignores:

```bash
python -m cuekeep.testing.tiny_qwen3vl /tmp/cuekeep_tiny
python scripts/make_pairs.py --out /tmp/cuekeep_pairs_dry --n 3 --seed 5 --size 352 288
python scripts/run_conditions.py experiments/E011-counterfactual-chart-pairs/config.gate.yaml --jobs 3 \
    --tag-prefix cuda-dryrun- --set model.id=/tmp/cuekeep_tiny --set pairs_dir=/tmp/cuekeep_pairs_dry \
    --set n_pairs=3 --set pairs_expected_sha256=null --set model.max_new_tokens=16      # expect "failed: none"
```

## Step 1: G12, counterfactual chart pairs (about 3 h, then about 3 h)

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

**1b. Run `full`, `fastv33` and `dstp` in parallel** (about 3 h):

```bash
GPUS=0 SCRIPT=scripts/run_conditions.py bash scripts/launch.sh experiments/E011-counterfactual-chart-pairs/config.gate.yaml --jobs 3
```

- **Progress.** The `launch.sh` log prints a line as each condition finishes, and `[conditions] done` at
  the end. Per-condition logs are in `runs/E011-counterfactual-chart-pairs/_launch/`.
- **After about 20 minutes, check** that each `results.jsonl` is growing (`wc -l runs/E011-*/2026*/results.jsonl`).
  Report early if every row has `hit_cap: true` or `think_closed: false`, or if a log shows an error.

**1c. When `dstp` has finished,** run FastV at DSTP's measured budget, naming the `dstp` run directory
(about 3 h):

```bash
GPUS=0 SCRIPT=scripts/run_conditions.py bash scripts/launch.sh experiments/E011-counterfactual-chart-pairs/config.gate.yaml \
    --conditions fastv-matched --jobs 1 \
    --set conditions.fastv-matched.keep_ratio_from_run=runs/E011-counterfactual-chart-pairs/<ts>-dstp
```

**1d. Analyse:**

```bash
python scripts/analyze_gates.py experiments/E011-counterfactual-chart-pairs/config.gate.yaml
```

- **Output.** It prints the tables and `gate/*`, and writes `runs/E011-counterfactual-chart-pairs/<ts>-analysis/`.
  Check its `runs_used.json`: it names the four condition runs it used.
- **If a condition was relaunched,** the analysis takes the latest finished run of each condition, so a
  half-finished run that is newer can be picked. In that case pass the four complete runs explicitly:
  `--runs runs/E011-.../<ts>-full runs/E011-.../<ts>-fastv33 runs/E011-.../<ts>-dstp runs/E011-.../<ts>-fastv-matched`.
- **Truncation.** If any condition hits the 8,192 cap on more than 15 % of images, say so in the report.
  It was a problem on MathVerse.

## Step 2: G13, evidence-mask timing (about 1 h with 4 jobs)

**Run this only if step 1 printed `gate/pass: true`.** If its verdict is `no_gap`, stop and report; the
human decides what comes next.

**Question.** If the key evidence (the edited bar) disappears partway through the reasoning, does the
answer change? Is the dependence front-loaded, or spread over the trace?

**Design.**
- **Items.** The first 30 pairs that `full` answers right on both images, using the edited image.
- **Conditions.** The key region, or a random region of the same shape, is masked from 0, 25, 50 or 75 %
  of the trace, plus a `full` rerun: 9 conditions × 30 items.
- **Per-step logs.** The runs also log DSTP's detection score, the attention on the key region and the
  entropy at layers 1, 18 and 35, in `steps.jsonl.gz`. **Keep those files.**

The ledger here still shows G12 as pending, so name the evidence in the override:

```bash
GPUS=0 SCRIPT=scripts/run_conditions.py bash scripts/launch.sh experiments/E012-evidence-mask-timing/config.gate.yaml \
    --jobs 4 --set source_run=runs/E011-counterfactual-chart-pairs/<ts>-full \
    --override-gates "G12 computed gate/pass true in runs/E011-counterfactual-chart-pairs/<ts>-analysis; ledger updated on the laptop"
python scripts/analyze_gates.py experiments/E012-evidence-mask-timing/config.gate.yaml
```

- **Fewer items.** If fewer than 30 pairs qualify, all that do are used, and the run summaries say so
  (`note`). Report the number.
- **`<ts>-full`** must be the step-1 `full` run, the one the G12 analysis used.

## Step 3: report

Encode and paste the two experiment folders (`.gz` files are left out automatically; they stay here):

```bash
encode_dir.sh runs/E011-counterfactual-chart-pairs > E011_output.txt
encode_dir.sh runs/E012-evidence-mask-timing > E012_output.txt
```

With the encodings, include a short status:

- **Gate results:** the tables and `gate/*` JSON that `analyze_gates.py` printed, for each gate. The
  `analysis.md` file is not included in the encoding, so paste it.
- **Pairs:** the `manifest.json` contents, and whether the digest matched.
- **Truncation:** the hit-cap rate per condition, which is in the tables.
- **Elapsed time:** wall-clock for each of steps 1b, 1c and 2.
- **Per-step log sizes:** `du -ch runs/E012-evidence-mask-timing/*/steps.jsonl.gz | tail -1` and
  `du -ch runs/E011-counterfactual-chart-pairs/*-dstp/steps.jsonl.gz | tail -1`. They size the next round.
- **Failures:** anything that failed, with its log.
- **Local changes:** `git status --short` and `git diff --stat`, plus the diff of any code you changed.

---

## After this round (on the laptop, not here)

The laptop records G12 and G13, ticks the progress table above and updates `research/results.md`. The
next experiments are listed in [research/roadmap.md](research/roadmap.md), and none of them is ready for
the server yet:
- **DSTP's detector.** It will run an analysis over the `.gz` step logs kept here.
- **Attention vs causal reliance per decoding step** (G8/G9, E007).
